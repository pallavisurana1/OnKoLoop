"""Generic Nextflow pipeline runner — any installed pipeline, not just the built-in DE flow.

Point ``$ONKOLOOP_PIPELINES`` at a directory of pipeline checkouts (written by
``experiments/00_setup_nfcore_pipelines.sh``: one ``<name>-<tag>/`` clone per pipeline, each
with a ``main.nf``). This module discovers what is installed, surfaces each pipeline's own
background (title/description from its ``nextflow_schema.json``), and launches any of them
with caller-supplied parameters. The launcher and NXF_HOME resolution are shared with the
DE adapter (``nextflow_de``), so one ``00_setup_nextflow.sh`` serves both routes.

CLI:
    python -m biomedical_executor.coscientist.nf_pipelines list
    python -m biomedical_executor.coscientist.nf_pipelines run rnaseq \
        --out-dir outputs/runs/nf_rnaseq -- --input samplesheet.csv -profile singularity
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from .nextflow_de import _launcher, _REPO_ROOT


def pipelines_dir() -> Optional[Path]:
    root = os.environ.get("ONKOLOOP_PIPELINES", "").strip()
    if root and Path(root).is_dir():
        return Path(root)
    return None


def _split_name_tag(dirname: str) -> tuple[str, str]:
    """``rnaseq-3.18.0`` -> (rnaseq, 3.18.0); a suffix is a tag only if it looks like one."""
    m = re.match(r"^(.*?)-(v?\d[\w.]*)$", dirname)
    return (m.group(1), m.group(2)) if m else (dirname, "")


def _background(pipeline_dir: Path) -> dict[str, str]:
    """Pipeline-authored description — the schema every nf-core release ships."""
    schema = pipeline_dir / "nextflow_schema.json"
    if schema.is_file():
        try:
            data = json.loads(schema.read_text())
            return {"title": str(data.get("title") or ""),
                    "description": str(data.get("description") or "")}
        except Exception:
            pass
    config = pipeline_dir / "nextflow.config"
    if config.is_file():
        m = re.search(r"""description\s*=\s*['"]([^'"]+)['"]""",
                      config.read_text(errors="replace"))
        if m:
            return {"title": "", "description": m.group(1)}
    return {"title": "", "description": ""}


def catalog() -> list[dict[str, Any]]:
    """Every runnable pipeline under $ONKOLOOP_PIPELINES, with its own background."""
    root = pipelines_dir()
    if root is None:
        return []
    entries = []
    for child in sorted(root.iterdir()):
        if not (child / "main.nf").is_file():
            continue
        name, tag = _split_name_tag(child.name)
        entries.append({"name": name, "version": tag, "path": str(child), **_background(child)})
    return entries


def resolve(name: str) -> Optional[Path]:
    """Match by directory name, unversioned name (newest tag wins), or exact path."""
    if Path(name).is_dir() and (Path(name) / "main.nf").is_file():
        return Path(name)
    matches = [e for e in catalog() if e["name"] == name or Path(e["path"]).name == name]
    if not matches:
        return None
    return Path(max(matches, key=lambda e: e["version"])["path"])


def run(name: str, args: list[str], *, out_dir: str | Path,
        log: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
    """Launch pipeline ``name`` with pass-through Nextflow/pipeline args.

    ``--outdir``/``-work-dir`` default under ``out_dir`` unless the caller supplies them.
    The exact command, exit code and output tails are recorded in nextflow_command.json.
    """
    say = log or (lambda _: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    launcher = _launcher()
    if launcher is None:
        return {"ok": False, "reason": ("nextflow launcher not found — run "
                                        "experiments/00_setup_nextflow.sh or set ONKOLOOP_NEXTFLOW")}
    target = resolve(name)
    if target is None:
        known = ", ".join(sorted({e["name"] for e in catalog()})) or "(none)"
        return {"ok": False, "reason": f"pipeline {name!r} not found under "
                                       f"$ONKOLOOP_PIPELINES — installed: {known}"}

    cmd = [str(launcher), "-q", "run", str(target / "main.nf")]
    if "-work-dir" not in args and "-w" not in args:
        cmd += ["-work-dir", str(out / "nf_work")]
    if "--outdir" not in args:
        cmd += ["--outdir", str(out / "results")]
    cmd += list(args)

    env = dict(os.environ)
    env.setdefault("NXF_HOME", str(_REPO_ROOT / "tools" / "nxf_home"))
    env.setdefault("NXF_DISABLE_CHECK_LATEST", "true")
    env["NXF_ANSI_LOG"] = "false"
    # ponytail: no NXF_OFFLINE default here — nf-core pipelines pull containers on first run;
    # export NXF_OFFLINE=true yourself once the singularity cache is warm.
    timeout = int(os.environ.get("BIOEXEC_NEXTFLOW_TIMEOUT", 24 * 3600))

    say(f"  [NF-PIPELINE] {target.name}: {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, env=env,
                              cwd=str(out))
    except subprocess.TimeoutExpired:
        return {"ok": False, "pipeline": target.name, "reason": f"timed out after {timeout}s"}
    (out / "nextflow_command.json").write_text(json.dumps({
        "command": cmd, "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-4000:], "stderr_tail": proc.stderr[-4000:],
    }, indent=2) + "\n")
    result = {"ok": proc.returncode == 0, "pipeline": target.name,
              "outdir": str(out / "results"), "reason": ""}
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        result["reason"] = "nextflow run failed: " + " | ".join(tail)
        say(f"  [NF-PIPELINE] FAILED (exit {proc.returncode}); see nextflow_command.json")
    else:
        say(f"  [NF-PIPELINE] {target.name} completed -> {result['outdir']}")
    return result


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    argv = list(sys.argv[1:] if argv is None else argv)
    # Split at the first "--" ourselves: argparse.REMAINDER would greedily swallow
    # --out-dir whenever it follows the pipeline name.
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="installed pipelines with their background")
    runp = sub.add_parser("run", help="run one pipeline; args after -- go to nextflow")
    runp.add_argument("name")
    runp.add_argument("--out-dir", required=True)
    ns = parser.parse_args(argv)
    if ns.cmd == "list":
        entries = catalog()
        if not entries:
            print("no pipelines found — set ONKOLOOP_PIPELINES (see "
                  "experiments/archive/00_setup_nfcore_pipelines.sh)", file=sys.stderr)
            return 1
        print(json.dumps(entries, indent=2))
        return 0
    res = run(ns.name, extra, out_dir=ns.out_dir, log=print)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
