#!/usr/bin/env python3
"""Aggregate the controlled CAFCW paper and paper+data model benchmark."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd

QUALITY = {
    "mean_overall_score": "Overall score", "mean_novelty": "Novelty",
    "mean_feasibility": "Feasibility", "mean_support": "Support",
    "mean_falsifiability": "Falsifiability", "mean_specificity": "Specificity",
    "mean_computable_testability": "Testability", "mean_control_adequacy": "Control adequacy",
    "mean_evidence_coverage": "Evidence coverage", "source_claim_link_rate": "Claim linkage",
    "comparison_gate_pass_rate": "Comparison gate",
}

def read(path: Path) -> dict:
    try: return json.loads(path.read_text())
    except Exception: return {}

def expected_cells() -> list[dict]:
    repo = Path(__file__).resolve().parents[2]
    models = [line.split("\t") for line in
              (repo / "experiments/cafcw2026/models.tsv").read_text().splitlines() if line.strip()]
    methods = [line.split("\t") for line in
               (repo / "experiments/cafcw2026/methods.tsv").read_text().splitlines() if line.strip()]
    return [{"mode": mode, "method_key": method[0], "model_tag": model[1], "repeat": repeat}
            for mode in ("paper", "paper+data") for method in methods for model in models
            for repeat in (1, 2, 3)]

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True, type=Path); ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for status_path in sorted((args.root / "status").glob("*.json")):
        s = read(status_path); run = Path(s.get("run_dir", "")); hyp_paths = sorted(run.rglob("hypotheses.json")) if run.exists() else []
        h = read(hyp_paths[0]) if hyp_paths else {}; metrics = h.get("metrics") or {}; execution = (h.get("run_meta") or {}).get("execution_metrics") or {}
        result_rows = read(run / "results.json") if run.exists() else []
        if not isinstance(result_rows, list): result_rows = []
        outcomes = {name: sum(r.get("status") == name for r in result_rows) for name in
                    ("supported", "refuted", "uncertain", "not_assessable", "not_testable",
                     "requirements_failed", "provision_failed", "analysis_failed", "execution_failed")}
        row = {k: s.get(k) for k in ("mode", "method_key", "method_label", "model_key", "model_tag", "model_label", "model_axis", "repeat", "status", "exit_code", "run_dir")}
        row.update({"report_md": (run / "report.md").is_file(), "report_pdf": (run / "report.pdf").is_file(),
                    "report_detailed_md": (run / "report_detailed.md").is_file(),
                    "report_detailed_pdf": (run / "report_detailed.pdf").is_file(),
                    "analysis_result": any(run.rglob("deseq2_results.tsv")) if run.exists() else False,
                    "wall_seconds": execution.get("wall_seconds"), "reported_tokens": execution.get("total_reported_tokens"),
                    "llm_calls": execution.get("llm_calls"), **{k: metrics.get(k) for k in QUALITY},
                    "n_hypotheses": metrics.get("n_hypotheses"), "n_results": len(result_rows),
                    "n_directional_verdicts": outcomes["supported"] + outcomes["refuted"],
                    **{f"n_{key}": value for key, value in outcomes.items()}})
        rows.append(row)
    if not rows: raise SystemExit(f"No status records found under {args.root}")
    frame = pd.DataFrame(rows).sort_values(["mode", "method_key", "model_label", "repeat"])
    outcome_columns = [c for c in frame if c.startswith("n_")]
    numeric = list(dict.fromkeys(
        ["wall_seconds", "reported_tokens", "llm_calls", "n_hypotheses", *QUALITY, *outcome_columns]))
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.to_csv(args.out_dir / "cafcw_all_runs.csv", index=False)
    observed_keys = {(str(r.mode), str(r.method_key), str(r.model_tag), int(r.repeat))
                     for r in frame.itertuples()
                     if pd.notna(r.method_key) and pd.notna(r.model_tag) and pd.notna(r.repeat)}
    absent = [{**cell, "status": "missing_status_record"} for cell in expected_cells()
              if (cell["mode"], cell["method_key"], cell["model_tag"], cell["repeat"])
              not in observed_keys]
    complete = frame[frame.status == "complete"].copy()
    if complete.empty:
        payload = {"benchmark_root": str(args.root), "expected_runs": 90,
                   "observed_status_records": len(frame), "completed_runs": 0,
                   "method_note": "No completed runs; inspect status records and Slurm logs.",
                   "missing_or_failed": (frame[["mode","method_key","model_tag","repeat","status","exit_code"]].to_dict("records") + absent)}
        (args.out_dir / "cafcw_benchmark_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2)); return 1
    grouped = complete.groupby(["mode", "method_key", "method_label", "model_key", "model_tag", "model_label"], dropna=False)[numeric].agg(["mean", "std", "count"])
    grouped.columns = [f"{a}_{b}" for a, b in grouped.columns]
    grouped = grouped.reset_index()
    expected = 3
    grouped["completion_rate"] = grouped["n_hypotheses_count"] / expected
    grouped.to_csv(args.out_dir / "cafcw_model_summary.csv", index=False)
    payload = {"benchmark_root": str(args.root), "expected_runs": 90, "observed_status_records": len(frame),
               "completed_runs": int((frame.status == "complete").sum()),
               "method_note": "Descriptive internal audit metrics; not biological correctness or an automatic winner claim.",
               "missing_or_failed": (frame.loc[frame.status != "complete", ["mode","method_key","model_tag","repeat","status","exit_code"]].to_dict("records") + absent)}
    (args.out_dir / "cafcw_benchmark_summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    methods = ["validated", "hybrid", "agentic"]
    fig, axes = plt.subplots(3, 3, figsize=(21, 15))
    for row_index, mode in enumerate(("paper", "paper+data")):
      for column_index, method in enumerate(methods):
        ax = axes[row_index, column_index]
        sub = complete[(complete["mode"] == mode) & (complete["method_key"] == method)]
        means = sub.groupby("model_label")[list(QUALITY)].mean()
        if means.empty:
            ax.axis("off"); ax.text(.5, .5, f"{mode} / {method}: no completed runs", ha="center", va="center")
            continue
        ax.imshow(means.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_yticks(range(len(means)), means.index); ax.set_xticks(range(len(QUALITY)), [QUALITY[k] for k in QUALITY], rotation=38, ha="right", fontsize=8)
        ax.set_title(f"{mode} / {method}", loc="left", weight="bold")
        for y in range(len(means)):
            for x in range(len(QUALITY)):
                value = means.iloc[y, x]
                if pd.notna(value): ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if value < .45 else "black")
    for ax, measure, title in ((axes[2,0], "wall_seconds", "Runtime (seconds)"),
                               (axes[2,1], "reported_tokens", "Reported tokens"),
                               (axes[2,2], "n_directional_verdicts", "Directional verdicts")):
        pivot = complete.groupby(["model_label", "method_key"])[measure].mean().unstack()
        pivot.plot.bar(ax=ax); ax.set_title(title, loc="left", weight="bold"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=30); ax.legend(title="Method", frameon=False)
    fig.suptitle("CAFCW 2026 — OnKoLoop model × validation-method benchmark", x=.01, ha="left", fontsize=17, weight="bold")
    fig.tight_layout(); fig.savefig(args.out_dir / "cafcw_model_benchmark.png", dpi=300, bbox_inches="tight"); fig.savefig(args.out_dir / "cafcw_model_benchmark.pdf", bbox_inches="tight")
    print(json.dumps(payload, indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
