#!/usr/bin/env python3
"""Nextflow process wrapper: publication figures from the completed DE artifacts.

Reuses generator/scripts/make_paper_figures.analysis_figure, which discovers
deseq2_results.tsv / local_de_manifest.json / pathway_enrichment.json under the run
directory. Optional: missing matplotlib writes a status file instead of failing the run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True,
                        help="directory containing the DE (and optional enrichment) outputs")
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    status = {"status": "completed", "run_dir": args.run_dir}
    try:
        # make_paper_figures lives in generator/scripts (not a package); locate it from
        # the repo layout this file ships in: <repo>/nextflow/bin/onko_figures.py
        repo = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo / "generator" / "scripts"))
        from make_paper_figures import analysis_figure
        artifacts = analysis_figure(Path(args.run_dir), out)
        status["artifacts"] = {k: str(v) for k, v in (artifacts or {}).items()} \
            if isinstance(artifacts, dict) else str(artifacts)
    except Exception as exc:
        status = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}",
                  "note": "figures are presentation artifacts; the DE tables remain valid"}
        print(f"FIGURES SKIPPED: {status['reason']}", flush=True)
    (out / "figures_status.json").write_text(json.dumps(status, indent=2, default=str) + "\n")
    print(f"FIGURES status={status['status']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
