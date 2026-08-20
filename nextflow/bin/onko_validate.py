#!/usr/bin/env python3
"""Nextflow process wrapper: validate the DE input contract before any computation.

Thin CLI over the existing validated modules (rna_contract / local_de); all scientific
logic stays single-sourced in pipeline/biomedical_executor. Exits non-zero with a clear
message when the contract is not satisfied, so the workflow fails fast at the first stage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--clinical", required=True)
    parser.add_argument("--factor", default="sample_type")
    parser.add_argument("--contrast-a", default="Primary Tumor")
    parser.add_argument("--contrast-b", default="Solid Tissue Normal")
    parser.add_argument("--out", default="validation.json")
    args = parser.parse_args(argv)

    from biomedical_executor.coscientist.rna_contract import MIN_GROUP, verify_log2_transform
    from biomedical_executor.coscientist.local_de import _assign_groups

    report: dict = {"matrix": args.matrix, "clinical": args.clinical,
                    "factor": args.factor, "contrast": [args.contrast_a, args.contrast_b]}
    failures = []

    transform = verify_log2_transform(args.matrix, log=lambda m: print(m, flush=True))
    report["transform_check"] = transform
    if not transform.get("is_log2_counts"):
        failures.append("matrix is not verified as raw counts or log2(count+1) of raw counts")

    try:
        tumour, normal, diagnostic = _assign_groups(
            args.matrix, args.clinical, factor=args.factor,
            contrast=(args.contrast_a, args.contrast_b))
        report["group_counts"] = {"a": len(tumour), "b": len(normal), **diagnostic}
        if len(tumour) < MIN_GROUP or len(normal) < MIN_GROUP:
            failures.append(f"insufficient samples per group (min {MIN_GROUP}): "
                            f"{len(tumour)} vs {len(normal)}")
    except Exception as exc:
        failures.append(f"sample-sheet join failed: {type(exc).__name__}: {exc}")

    report["ok"] = not failures
    report["failures"] = failures
    Path(args.out).write_text(json.dumps(report, indent=2, default=str) + "\n")
    if failures:
        print("VALIDATION FAILED:\n  - " + "\n  - ".join(failures), file=sys.stderr, flush=True)
        return 1
    print(f"VALIDATION OK: {report['group_counts']['a']} vs {report['group_counts']['b']} "
          f"samples on factor {args.factor!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
