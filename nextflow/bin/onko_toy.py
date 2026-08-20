#!/usr/bin/env python3
"""Nextflow process wrapper: generate the seeded toy dataset for the test profile.

Reuses the exact fixture from biomedical_executor.coscientist.test_toy_end_to_end
(160 genes x 8 TCGA-style samples, rng seed 31, 32 planted true positives), so the
Nextflow test profile and the Python toy test validate the same contract.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="toy")
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from biomedical_executor.coscientist.test_toy_end_to_end import _toy
    matrix, clinical = _toy(out)
    print(f"TOY matrix={matrix}")
    print(f"TOY clinical={clinical}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
