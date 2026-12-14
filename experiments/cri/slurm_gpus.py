#!/usr/bin/env python3
"""Report GPU capacity and choose an eligible Slurm partition for OnKoLoop."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

_UNAVAILABLE_STATES = {
    "DOWN",
    "DRAIN",
    "FAIL",
    "FUTURE",
    "POWERED_DOWN",
    "POWERING_DOWN",
    "NO_RESPOND",
    "RESERVED",
    "MAINT",
}
_USABLE_STATES = {"IDLE", "MIXED", "ALLOCATED", "COMPLETING"}


@dataclass(frozen=True)
class PartitionCapacity:
    name: str
    gpu_total: int
    gpu_available: int
    idle_nodes: int
    available_nodes: int
    gpu_nodes: int


def _run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required Slurm command is unavailable: {command[0]}") from exc


def _gpu_count(gres: str) -> int:
    total = 0
    for resource in gres.split(","):
        parts = resource.split("(")[0].split(":")
        if parts and parts[0] == "gpu" and parts[-1].isdigit():
            total += int(parts[-1])
    return total


def _fields(line: str) -> dict[str, str]:
    matches = list(re.finditer(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=", line))
    fields = {}
    for index, match in enumerate(matches):
        value_start = match.end()
        value_end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
        fields[match.group(1)] = line[value_start:value_end].strip()
    return fields


def _gpu_tres_count(tres: str) -> int:
    entries = re.findall(r"(?:^|,)gres/gpu(?::[^=,]+)?=(\d+)", tres)
    if not entries:
        return 0
    typed_entries = re.findall(r"(?:^|,)gres/gpu:[^=,]+=(\d+)", tres)
    return sum(map(int, typed_entries or entries))


def _allocated_gpu_count(fields: dict[str, str]) -> int:
    allocated_tres = fields.get("AllocTRES", "")
    if re.search(r"(?:^|,)gres/gpu(?::[^=,]+)?=", allocated_tres):
        return _gpu_tres_count(allocated_tres)
    return _gpu_count(fields.get("GresUsed", ""))


def parse_scontrol_nodes(rows: str) -> list[PartitionCapacity]:
    """Parse Slurm node TRES to estimate unallocated GPUs, including on mixed nodes."""
    partitions: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "gpu_total": 0,
            "gpu_available": 0,
            "idle_nodes": 0,
            "available_nodes": 0,
            "gpu_nodes": 0,
        }
    )
    for line in rows.splitlines():
        fields = _fields(line.strip())
        if not fields:
            continue
        gpu_count = _gpu_tres_count(fields.get("CfgTRES", ""))
        if not gpu_count:
            gpu_count = _gpu_count(fields.get("Gres", ""))
        if not gpu_count:
            continue
        state_parts = [
            part.rstrip("*~#")
            for part in fields.get("State", "").upper().split("+")
        ]
        partitions_for_node = fields.get("Partitions", "").split(",")
        if (
            not state_parts
            or state_parts[0] not in _USABLE_STATES
            or any(state_part in _UNAVAILABLE_STATES for state_part in state_parts)
        ):
            available_gpu_count = 0
        else:
            allocated = _allocated_gpu_count(fields)
            available_gpu_count = max(0, gpu_count - allocated)
        partitions_for_node = [
            partition.rstrip("*")
            for partition in partitions_for_node
            if partition and partition != "(null)"
        ]
        if not partitions_for_node:
            continue
        for partition in partitions_for_node:
            counts = partitions[partition]
            counts["gpu_total"] += gpu_count
            counts["gpu_available"] += available_gpu_count
            counts["gpu_nodes"] += 1
            if state_parts == ["IDLE"] and available_gpu_count == gpu_count:
                counts["idle_nodes"] += 1
            if available_gpu_count:
                counts["available_nodes"] += 1

    return [
        PartitionCapacity(name=name, **counts)
        for name, counts in sorted(partitions.items())
    ]


def query_capacities() -> list[PartitionCapacity]:
    result = _run(["scontrol", "show", "nodes", "-o"])
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"scontrol failed: {detail}")
    capacities = parse_scontrol_nodes(result.stdout)
    if not capacities:
        raise RuntimeError("Slurm reported no GPU nodes or no parseable GPU TRES.")
    return capacities


def _test_request(
    partition: str,
    gpus: int,
    *,
    cpus: int,
    memory: str,
    walltime: str,
) -> tuple[bool, str]:
    result = _run(
        [
            "sbatch",
            "--test-only",
            f"--partition={partition}",
            f"--gres=gpu:{gpus}",
            f"--cpus-per-task={cpus}",
            f"--mem={memory}",
            f"--time={walltime}",
            "--wrap=true",
        ]
    )
    detail = (result.stdout + result.stderr).strip().replace("\n", " ")
    return result.returncode == 0, detail


def choose_partition(
    capacities: Sequence[PartitionCapacity],
    *,
    gpus: int,
    allowed_partitions: Sequence[str] = (),
    cpus: int = 8,
    memory: str = "64G",
    walltime: str = "08:00:00",
) -> str:
    if gpus < 1:
        raise ValueError("GPU request must be at least one.")
    allowed = set(allowed_partitions)
    candidates = [
        item
        for item in capacities
        if item.gpu_available >= gpus and (not allowed or item.name in allowed)
    ]
    candidates.sort(key=lambda item: (-item.gpu_available, item.name))
    for candidate in candidates:
        accepted, detail = _test_request(
            candidate.name,
            gpus,
            cpus=cpus,
            memory=memory,
            walltime=walltime,
        )
        if accepted:
            print(
                f"Selected partition {candidate.name}: estimated available GPUs "
                f"{candidate.gpu_available}/{candidate.gpu_total}; scheduler check: {detail}",
                file=sys.stderr,
            )
            return candidate.name
        print(
            f"Skipping {candidate.name}: scheduler rejected this request: {detail}",
            file=sys.stderr,
        )

    filter_note = (
        f" within configured partitions {', '.join(sorted(allowed))}"
        if allowed
        else ""
    )
    raise RuntimeError(
        f"No eligible partition{filter_note} has {gpus} estimated available GPU(s) and accepts "
        "the requested job. Try again later, lower ONKO_NGPUS, or set "
        "ONKO_AUTO_GPU_PARTITION=0 and use your configured partition. "
        "GPU allocations can change after the snapshot; Slurm may still queue the job."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("status", help="show GPU TRES and available-GPU estimates")
    choose = subparsers.add_parser("choose", help="print a Slurm partition for a GPU request")
    choose.add_argument("--gpus", type=int, required=True)
    choose.add_argument("--partitions", default="", help="comma-separated partition allowlist")
    choose.add_argument("--cpus", type=int, default=8)
    choose.add_argument("--memory", default="64G")
    choose.add_argument("--walltime", default="08:00:00")
    args = parser.parse_args(argv)

    try:
        capacities = query_capacities()
        if args.action == "status":
            print(
                "PARTITION  AVAILABLE_GPU_ESTIMATE  GPU_TOTAL  NODES_WITH_FREE_GPUS  "
                "IDLE_NODES  GPU_NODES"
            )
            for item in capacities:
                print(
                    f"{item.name:<10} {item.gpu_available:<22} {item.gpu_total:<10} "
                    f"{item.available_nodes:<21} {item.idle_nodes:<11} {item.gpu_nodes}"
                )
            print(
                "\nAvailability is estimated from configured minus allocated GPU TRES. "
                "It is a point-in-time snapshot; Slurm assigns the actual GPU when a job starts."
            )
            return 0

        allowlist = [value for value in args.partitions.split(",") if value]
        selected = choose_partition(
            capacities,
            gpus=args.gpus,
            allowed_partitions=allowlist,
            cpus=args.cpus,
            memory=args.memory,
            walltime=args.walltime,
        )
        print(selected)
        return 0
    except (RuntimeError, ValueError) as exc:
        print(f"GPU partition selection failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
