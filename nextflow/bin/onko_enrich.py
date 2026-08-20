#!/usr/bin/env python3
"""Nextflow process wrapper: post-DE annotation + local MSigDB pathway enrichment.

Delegates to biomedical_executor.coscientist.pathway_analysis. This stage is deliberately
after the statistical test: annotation and pathways can never affect filtering, the DE
model, or the verdict. It degrades gracefully — a missing OptimusKG/lake resource writes
an 'unavailable' status instead of failing the workflow.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="deseq2_results.tsv from the DE stage")
    parser.add_argument("--out-dir", default="enrich")
    args = parser.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "enrichment_status.json"
    try:
        from biomedical_executor.coscientist.bioknowledge import load_kb
        from biomedical_executor.coscientist.pathway_analysis import annotate_and_enrich
        kb = load_kb()
        payload = annotate_and_enrich(args.results, kb=kb, out_dir=out)
        payload["status"] = "completed"
    except Exception as exc:
        payload = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}",
                   "note": ("annotation/enrichment is an optional interpretation layer; "
                            "the DE result stands on its own")}
        print(f"ENRICHMENT SKIPPED: {payload['reason']}", flush=True)
    status_path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(f"ENRICHMENT status={payload.get('status')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
