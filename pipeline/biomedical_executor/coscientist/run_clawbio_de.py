"""Run the capability-selected ClawBio RNA-seq DE adapter directly.

This is intentionally a small diagnostic entry point: it exercises the same adapter that
the data+prompt pipeline calls, without an LLM, Galaxy, or a network dependency.  It is
useful for establishing that the numerical analysis substrate works before an agentic run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import clawbio_de


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, help="Xena gene-by-sample log2(count+1) TSV")
    parser.add_argument("--clinical", required=True, help="TCGA clinical/biospecimen TSV")
    parser.add_argument("--out-dir", required=True, help="New or empty result directory")
    parser.add_argument("--factor", default="sample_type")
    parser.add_argument("--tumour", default="Primary Tumor")
    parser.add_argument("--normal", default="Solid Tissue Normal")
    args = parser.parse_args(argv)

    for label, value in (("matrix", args.matrix), ("clinical", args.clinical)):
        if not Path(value).is_file():
            parser.error(f"{label} does not exist: {value}")
    if not clawbio_de.available():
        parser.error("ClawBio is not installed; run experiments/check_clawbio_rnaseq.sh --install")

    result = clawbio_de.run(
        args.matrix, args.clinical, out_dir=args.out_dir, factor=args.factor,
        contrast=(args.tumour, args.normal), log=print,
    )
    print("CLAWBIO_ADAPTER_JSON:" + json.dumps(result.to_dict(), sort_keys=True, default=str))
    if not result.ok:
        print("ClawBio adapter failed: " + result.reason)
        return 1
    print(f"ClawBio adapter complete: {result.n_genes:,} genes; outputs in {Path(args.out_dir).resolve()}")
    for label, path in result.outputs.items():
        print(f"  {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
