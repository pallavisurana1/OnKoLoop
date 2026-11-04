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

def rows_of(path: Path):
    return [l.split("\t") for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]

def expected_cells(repeats: int = 3, include_large: bool = False) -> list[dict]:
    repo = Path(__file__).resolve().parents[2]
    def rows(name):
        path = repo / "steps" / ("models.tsv" if name == "models.tsv" else "step3_gwasmeta/methods.tsv")
        return [line.split("\t") for line in path.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
    models, methods = rows("models.tsv"), rows("methods.tsv")
    large = repo / "steps/models_large.tsv"
    if include_large and large.is_file():     # (registry_key, tag, label, axis) — same column order as models.tsv
        models += [r for r in rows_of(large)]
    return [{"mode": mode, "method_key": method[0], "method_label": method[1],
             "model_key": model[0], "model_tag": model[1], "model_label": model[2], "repeat": repeat}
            for mode in ("paper", "paper+data") for method in methods for model in models
            for repeat in range(1, repeats + 1)]

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True, type=Path); ap.add_argument("--out-dir", required=True, type=Path); ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    large_tags = {r[1] for r in rows_of(Path(__file__).resolve().parents[1] / "models_large.tsv")} if (Path(__file__).resolve().parents[1] / "models_large.tsv").is_file() else set()
    include_large = False
    for status_path in sorted((args.root / "step3_gwasmeta/status").glob("*.json")):
        s = read(status_path)
        if str(s.get("model_key", "")).startswith("argo-"): continue      # frontier arm is summarised in step 6 figures
        include_large = include_large or s.get("model_tag") in large_tags
        if not isinstance(s, dict) or not s.get("run_dir"):
            raise SystemExit(f"Invalid status record (missing run_dir): {status_path}")
        run = Path(s["run_dir"])
        hyp_paths = [run / "generator/hypotheses.json"] if (run / "generator/hypotheses.json").is_file() else []
        h = read(hyp_paths[0]) if hyp_paths else {}; metrics = h.get("metrics") or {}; execution = (h.get("run_meta") or {}).get("execution_metrics") or {}
        result_rows = read(run / "results.json") if run.exists() else []
        if not isinstance(result_rows, list): result_rows = []
        stage_counts = {
            "analysis_attempted": sum(
                (r.get("execution_trace") or {}).get("analysis_attempted") is True
                for r in result_rows),
            "metrics_emitted": sum(
                (r.get("execution_trace") or {}).get("metrics_emitted") is True
                for r in result_rows),
            "verdict_completed": sum(
                (r.get("execution_trace") or {}).get("verdict_completed") is True
                for r in result_rows),
        }
        outcomes = {name: sum(r.get("status") == name for r in result_rows) for name in
                    ("supported", "refuted", "uncertain", "not_assessable", "not_testable",
                     "requirements_failed", "provision_failed", "analysis_failed", "execution_failed")}
        row = {k: s.get(k) for k in ("mode", "method_key", "method_label", "model_key", "model_tag", "model_label", "model_axis", "repeat", "status", "exit_code", "run_dir")}
        row.update({"report_md": (run / "report.md").is_file(), "report_pdf": (run / "report.pdf").is_file(),
                    "report_detailed_md": (run / "report_detailed.md").is_file(),
                    "report_detailed_pdf": (run / "report_detailed.pdf").is_file(),
                    "analysis_result": stage_counts["metrics_emitted"] > 0,
                    "wall_seconds": execution.get("wall_seconds"), "reported_tokens": execution.get("total_reported_tokens"),
                    "llm_calls": execution.get("llm_calls"), **{k: metrics.get(k) for k in QUALITY},
                    "n_hypotheses": metrics.get("n_hypotheses"), "n_results": len(result_rows),
                    **{f"n_{key}": value for key, value in stage_counts.items()},
                    "n_directional_verdicts": outcomes["supported"] + outcomes["refuted"],
                    **{f"n_{key}": value for key, value in outcomes.items()}})
        rows.append(row)
    keys = ["mode", "method_key", "model_tag", "repeat"]
    expected_frame = pd.DataFrame(expected_cells(args.repeats, include_large))
    observed_count = len(rows)
    observed = pd.DataFrame(rows) if rows else pd.DataFrame(columns=keys + ["status"])
    if observed.duplicated(keys).any():
        raise SystemExit("Duplicate benchmark cells; refusing to double-count repeats")
    unexpected = observed.merge(expected_frame[keys], on=keys, how="left", indicator=True)
    if (unexpected["_merge"] == "left_only").any():
        raise SystemExit("Unexpected benchmark cell; use a separate benchmark design")
    frame = expected_frame.merge(observed, on=keys, how="left", suffixes=("_expected", ""))
    for name in ("method_label", "model_key", "model_label"):
        if name + "_expected" in frame:
            frame[name] = frame[name].fillna(frame.pop(name + "_expected"))
    frame["status"] = frame["status"].fillna("missing_status_record")
    for name in ("exit_code", "wall_seconds", "reported_tokens", "llm_calls", "n_hypotheses", *QUALITY):
        if name not in frame: frame[name] = float("nan")
    frame = frame.sort_values(["mode", "method_key", "model_label", "repeat"])
    outcome_columns = [c for c in frame if c.startswith("n_")]
    numeric = list(dict.fromkeys(
        ["wall_seconds", "reported_tokens", "llm_calls", "n_hypotheses", *QUALITY, *outcome_columns]))
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.to_csv(args.out_dir / "gwasmeta_all_runs.csv", index=False)
    observed_keys = {(str(r.mode), str(r.method_key), str(r.model_tag), int(r.repeat))
                     for r in frame.itertuples()
                     if pd.notna(r.method_key) and pd.notna(r.model_tag) and pd.notna(r.repeat)}
    absent = [{**cell, "status": "missing_status_record"} for cell in expected_cells(args.repeats, include_large)
              if (cell["mode"], cell["method_key"], cell["model_tag"], cell["repeat"])
              not in observed_keys]
    complete = frame[frame.status == "complete"].copy()
    group_keys = ["mode", "method_key", "method_label", "model_key", "model_tag", "model_label"]
    completed_per_group = complete.groupby(group_keys, dropna=False).size().rename("completed_runs")
    grouped = complete.groupby(group_keys, dropna=False)[numeric].agg(["mean", "std", "count"])
    grouped.columns = [f"{a}_{b}" for a, b in grouped.columns]
    grouped = (expected_frame[group_keys].drop_duplicates()
               .merge(grouped.reset_index(), on=group_keys, how="left")
               .merge(completed_per_group.reset_index(), on=group_keys, how="left"))
    grouped["completed_runs"] = grouped["completed_runs"].fillna(0).astype(int)
    expected = args.repeats
    grouped["completion_rate"] = grouped["completed_runs"] / expected
    grouped.to_csv(args.out_dir / "gwasmeta_model_summary.csv", index=False)
    payload = {"benchmark_root": str(args.root), "expected_runs": len(expected_frame), "observed_status_records": observed_count,
               "completed_runs": int((frame.status == "complete").sum()),
               "method_note": "Descriptive internal audit metrics; not biological correctness or an automatic winner claim.",
               "missing_or_failed": (frame.loc[frame.status != "complete", ["mode","method_key","model_tag","repeat","status","exit_code"]].astype(object).where(lambda x: x.notna(), None).to_dict("records") + absent)}
    (args.out_dir / "gwasmeta_benchmark_summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    if complete.empty:
        print(json.dumps(payload, indent=2)); return 1

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    methods = list(dict.fromkeys(expected_frame["method_key"]))
    fig, axes = plt.subplots(3, max(3, len(methods)), figsize=(7 * max(3, len(methods)), 15))
    for row_index, mode in enumerate(("paper", "paper+data")):
      for column_index in range(axes.shape[1]):
        ax = axes[row_index, column_index]
        if column_index >= len(methods): ax.axis("off"); continue
        method = methods[column_index]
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
    for ax, measure, title in ((axes[2,0], "wall_seconds", "Generator runtime (seconds)"),
                               (axes[2,1], "reported_tokens", "Generator reported tokens"),
                               (axes[2,2], "n_directional_verdicts", "Directional verdicts")):
        pivot = complete.groupby(["model_label", "method_key"])[measure].mean().unstack()
        pivot.plot.bar(ax=ax); ax.set_title(title, loc="left", weight="bold"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=30); ax.legend(title="Method", frameon=False)
    fig.suptitle("OnKoLoop 2026 — GWASMeta model benchmark (local models)", x=.01, ha="left", fontsize=17, weight="bold")
    fig.tight_layout(); fig.savefig(args.out_dir / "gwasmeta_model_benchmark.png", dpi=300, bbox_inches="tight"); fig.savefig(args.out_dir / "gwasmeta_model_benchmark.pdf", bbox_inches="tight")
    print(json.dumps(payload, indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
