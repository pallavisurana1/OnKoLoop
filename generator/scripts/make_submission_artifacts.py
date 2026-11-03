"""Create a journal-submission artifact folder from OnKoLoop runs.

This writes machine-readable figure specifications and summary tables. If matplotlib is
available it also renders basic audit plots; human-scientist validation remains an input
CSV/JSON and is never fabricated by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def load_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_framework(out: Path, run: Dict[str, Any]) -> None:
    (out / "fig1_framework.json").write_text(json.dumps({
        "title": "OnKoLoop paired-paper hypothesis workflow",
        "nodes": [
            {"id": "papers", "label": "One or two paper-analysis JSON inputs"},
            {"id": "claims", "label": "Claim ledger with page/section provenance"},
            {"id": "evidence", "label": "Local data lake, Harmonizome, OptimusKG, literature"},
            {"id": "agents", "label": "Domain agents and critical reviewer"},
            {"id": "contracts", "label": "Typed analysis contracts and replication plans"},
            {"id": "outputs", "label": "Ranked hypotheses, evidence graph, journal artifacts"},
        ],
        "edges": [
            ["papers", "claims"], ["claims", "agents"], ["evidence", "agents"],
            ["agents", "contracts"], ["contracts", "outputs"],
        ],
        "provenance": "Generated from an OnKoLoop hypotheses.json run.",
    }, indent=2))


def rows_from_run(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    meta = run.get("run_meta", {}) or {}
    metrics = run.get("metrics", {}) or {}
    return [{
        "run": meta.get("created_at", ""),
        "model_profile": meta.get("model_profile", ""),
        "n_hypotheses": metrics.get("n_hypotheses", 0),
        "mean_overall_score": metrics.get("mean_overall_score", 0),
        "mean_novelty": metrics.get("mean_novelty", 0),
        "mean_support": metrics.get("mean_support", 0),
        "mean_falsifiability": metrics.get("mean_falsifiability", 0),
        "mean_computable_testability": metrics.get("mean_computable_testability", 0),
        "mean_control_adequacy": metrics.get("mean_control_adequacy", 0),
        "claim_coverage_rate": (meta.get("claim_portfolio") or {}).get("coverage_rate", 0),
        "llm_calls": (meta.get("execution_metrics") or {}).get("llm_calls", 0),
        "wall_seconds": (meta.get("execution_metrics") or {}).get("wall_seconds", 0),
    }]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True,
                        help="Path to hypotheses.json; repeat for model/paper comparisons.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--human-validation",
                        help="Optional CSV with hypothesis_id, novelty, correctness, testability, feasibility.")
    args = parser.parse_args()

    out = Path(args.out_dir)
    figures = out / "figures"
    tables = out / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    runs = [load_json(Path(path)) for path in args.run]
    for run in runs:
        write_framework(out, run)

    rows = [row for run in runs for row in rows_from_run(run)]
    with (tables / "run_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["run"])
        writer.writeheader()
        writer.writerows(rows)

    top = []
    for run in runs:
        for hypothesis in run.get("hypotheses", [])[:3]:
            top.append({
                "statement": hypothesis.get("statement", ""),
                "overall_score": hypothesis.get("overall_score", 0),
                "source_claim_ids": ",".join(hypothesis.get("source_claim_ids", [])),
                "known_vs_speculative": hypothesis.get("known_vs_speculative", ""),
            })
    (tables / "top_hypotheses.json").write_text(json.dumps(top, indent=2))
    (out / "figures_manifest.json").write_text(json.dumps({
        "figures": [
            {"id": "fig1", "file": "fig1_framework.json", "type": "framework_spec"},
            {"id": "fig2a", "file": "tables/run_metrics.csv", "type": "model_comparison_data"},
            {"id": "fig3", "file": "tables/top_hypotheses.json", "type": "top_hypotheses_data"},
            {"id": "fig4", "file": "human_validation_template.csv", "type": "human_validation_pending"},
            {"id": "fig5", "file": "tables/run_metrics.csv", "type": "economics_and_runtime_data"},
        ],
        "note": "Figure rendering and human validation are intentionally separate from scientific generation.",
    }, indent=2))
    if args.human_validation:
        (out / "human_validation.csv").write_text(Path(args.human_validation).read_text())
    else:
        (out / "human_validation_template.csv").write_text(
            "hypothesis_id,novelty,correctness,testability,feasibility,overclaiming_risk,reviewer_id\n"
        )
    print(json.dumps({"out_dir": str(out), "runs": len(runs), "top_hypotheses": len(top)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
