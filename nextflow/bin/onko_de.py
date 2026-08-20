#!/usr/bin/env python3
"""Nextflow process wrapper: run the validated DE executor (native PyDESeq2 or ClawBio).

Delegates to biomedical_executor.coscientist.local_de / clawbio_de so the Nextflow route
and the agentic route execute the identical, versioned analysis code.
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
    parser.add_argument("--out-dir", default="de")
    parser.add_argument("--factor", default="sample_type")
    parser.add_argument("--contrast-a", default="Primary Tumor")
    parser.add_argument("--contrast-b", default="Solid Tissue Normal")
    parser.add_argument("--backend", default="local", choices=["local", "clawbio"])
    args = parser.parse_args(argv)

    if args.backend == "clawbio":
        from biomedical_executor.coscientist import clawbio_de as executor
        if not executor.available():
            print("ClawBio requested but the clawbio package is not installed "
                  "(run experiments/00_check_clawbio.sh --install)", file=sys.stderr)
            return 2
    else:
        from biomedical_executor.coscientist import local_de as executor

    result = executor.run(args.matrix, args.clinical, out_dir=args.out_dir,
                          factor=args.factor,
                          contrast=(args.contrast_a, args.contrast_b),
                          log=lambda m: print(m, flush=True))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "de_result.json").write_text(json.dumps(result.to_dict(), indent=2, default=str) + "\n")
    if not result.ok:
        print(f"DE FAILED: {result.reason}", file=sys.stderr, flush=True)
        return 1
    print(f"DE OK: method={result.manifest.get('method')} genes={result.n_genes}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
