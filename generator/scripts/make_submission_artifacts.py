"""Create a journal-submission artifact folder from OnKoLoop runs.

This writes machine-readable figure specifications, summary tables, and deterministic
PNG plots. Human-scientist validation remains an input CSV/JSON and is never fabricated
by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def render_plots(rows: List[Dict[str, Any]], top: List[Dict[str, Any]], figures: Path) -> Dict[str, Any]:
    """Render audit plots without making plotting a runtime dependency."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {
            "status": "matplotlib unavailable; CSV/JSON artifacts were written without PNG plots.",
            "files": [],
        }

    run_labels = [str(row.get("model_profile") or row.get("run") or f"run {i + 1}")
                  for i, row in enumerate(rows)]
    scores = [float(row.get("mean_overall_score") or 0) for row in rows]
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(run_labels)), 4.5))
    ax.bar(run_labels, scores, color="#277da1")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean overall hypothesis score")
    ax.set_title("Fig. 2a — OnKoLoop run comparison")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figures / "fig2a_model_comparison.png", dpi=300)
    plt.close(fig)

    top_sorted = sorted(top, key=lambda row: float(row.get("overall_score") or 0), reverse=True)[:10]
    labels = [f"H{i + 1}" for i in range(len(top_sorted))]
    scores = [float(row.get("overall_score") or 0) for row in top_sorted]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(labels[::-1], scores[::-1], color="#43aa8b")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Overall score")
    ax.set_title("Fig. 3 — Ranked hypothesis scores")
    fig.tight_layout()
    fig.savefig(figures / "fig3_top_hypotheses.png", dpi=300)
    plt.close(fig)

    wall = [float(row.get("wall_seconds") or 0) for row in rows]
    calls = [float(row.get("llm_calls") or 0) for row in rows]
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    positions = list(range(len(run_labels) if rows else 1))
    xlabels = run_labels
    ax1.bar(positions, wall, color="#f8961e", label="Wall seconds")
    ax1.set_ylabel("Wall seconds")
    ax1.set_xticks(positions, xlabels, rotation=25, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(positions, calls, color="#577590", marker="o", label="LLM calls")
    ax2.set_ylabel("LLM calls")
    ax1.set_title("Fig. 5 — Runtime and model-use economics")
    fig.tight_layout()
    fig.savefig(figures / "fig5_economics.png", dpi=300)
    plt.close(fig)
    return {
        "status": "Rendered Fig. 2a, Fig. 3, and Fig. 5 PNG plots.",
        "files": [
            "figures/fig2a_model_comparison.png",
            "figures/fig3_top_hypotheses.png",
            "figures/fig5_economics.png",
        ],
    }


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
    plot_status = render_plots(rows, top, figures)
    rendered = set(plot_status["files"])
    validation_file = "human_validation.csv" if args.human_validation else "human_validation_template.csv"
    figure_manifest = [
        {"id": "fig1", "file": "fig1_framework.json", "type": "framework_spec"},
        {
            "id": "fig4",
            "file": validation_file,
            "type": "human_validation_complete" if args.human_validation else "human_validation_pending",
        },
    ]
    for figure_id, filename, data, figure_type in (
        ("fig2a", "figures/fig2a_model_comparison.png", "tables/run_metrics.csv", "model_comparison"),
        ("fig3", "figures/fig3_top_hypotheses.png", "tables/top_hypotheses.json", "top_hypotheses"),
        ("fig5", "figures/fig5_economics.png", "tables/run_metrics.csv", "economics_and_runtime"),
    ):
        if filename in rendered:
            figure_manifest.append({
                "id": figure_id, "file": filename, "data": data, "type": figure_type,
            })
    (out / "figures_manifest.json").write_text(json.dumps({
        "figures": figure_manifest,
        "plot_status": plot_status,
        "note": "Plots are deterministic summaries of run artifacts; human validation is never fabricated.",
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
