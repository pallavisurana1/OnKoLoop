#!/usr/bin/env python3
"""Aggregate the Argo frontier-model benchmark, optionally compared against the local
(cafcw2026) benchmark.

Not a generalization of compare_cafcw_models.py: that script hard-codes a strict
5-model x 3-method x 2-mode x 3-repeat shape. This one covers argo2026's simpler shape
(one run per mode/model, no method sweep, no repeats) with the same correctness checks:
duplicate detection, every expected cell accounted for, no silent dropped failures.
"""
from __future__ import annotations
import argparse
import json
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
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def load_models_tsv(path: Path) -> list[tuple[str, str, str]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        model_id = parts[0]
        label = parts[1] if len(parts) > 1 else model_id
        notes = parts[2] if len(parts) > 2 else ""
        rows.append((model_id, label, notes))
    return rows


def expected_cells(models_tsv: Path, modes: list[str]) -> list[dict]:
    models = load_models_tsv(models_tsv)
    return [{"mode": mode, "model_tag": model_id, "model_label": label}
            for mode in modes for model_id, label, _notes in models]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path, help="argo2026 benchmark output root")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--models-tsv", type=Path, default=Path(__file__).with_name("models.tsv"))
    ap.add_argument("--modes", nargs="+", default=["paper"], choices=["paper", "paper+data"])
    ap.add_argument("--compare-with-root", type=Path, default=None,
                    help="an existing cafcw2026 benchmark root, to overlay local-model results")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for status_path in sorted((args.root / "status").glob("*.json")):
        s = read(status_path)
        if not isinstance(s, dict) or not s.get("run_dir"):
            raise SystemExit(f"Invalid status record (missing run_dir): {status_path}")
        run = Path(s["run_dir"])
        hyp_path = run / "generator/hypotheses.json"
        h = read(hyp_path) if hyp_path.is_file() else {}
        metrics = h.get("metrics") or {}
        execution = (h.get("run_meta") or {}).get("execution_metrics") or {}
        result_rows = read(run / "results.json") if run.exists() else []
        if not isinstance(result_rows, list):
            result_rows = []
        outcomes = {name: sum(r.get("status") == name for r in result_rows) for name in
                    ("supported", "refuted", "uncertain", "not_assessable", "not_testable",
                     "requirements_failed", "provision_failed", "analysis_failed", "execution_failed")}
        row = {k: s.get(k) for k in ("mode", "model_key", "model_tag", "status", "exit_code", "run_dir")}
        row.update({
            "report_md": (run / "report.md").is_file(), "report_pdf": (run / "report.pdf").is_file(),
            "report_detailed_md": (run / "report_detailed.md").is_file(),
            "report_detailed_pdf": (run / "report_detailed.pdf").is_file(),
            "wall_seconds": execution.get("wall_seconds"), "reported_tokens": execution.get("total_reported_tokens"),
            "llm_calls": execution.get("llm_calls"), **{k: metrics.get(k) for k in QUALITY},
            "n_hypotheses": metrics.get("n_hypotheses"), "n_results": len(result_rows),
            "n_directional_verdicts": outcomes["supported"] + outcomes["refuted"],
            **{f"n_{key}": value for key, value in outcomes.items()},
        })
        rows.append(row)

    keys = ["mode", "model_tag"]
    expected_frame = pd.DataFrame(expected_cells(args.models_tsv, args.modes))
    observed_count = len(rows)
    observed = pd.DataFrame(rows) if rows else pd.DataFrame(columns=keys + ["status"])
    if observed.duplicated(keys).any():
        raise SystemExit("Duplicate benchmark cells; refusing to double-count runs")
    unexpected = observed.merge(expected_frame[keys], on=keys, how="left", indicator=True)
    if (unexpected["_merge"] == "left_only").any():
        raise SystemExit("Unexpected benchmark cell (model not in models.tsv, or wrong --modes)")

    frame = expected_frame.merge(observed, on=keys, how="left", suffixes=("_expected", ""))
    if "model_label_expected" in frame:
        frame["model_label"] = frame["model_label"].fillna(frame.pop("model_label_expected"))
    frame["status"] = frame["status"].fillna("missing_status_record")
    for name in ("exit_code", "wall_seconds", "reported_tokens", "llm_calls", "n_hypotheses", *QUALITY):
        if name not in frame:
            frame[name] = float("nan")
    frame = frame.sort_values(["mode", "model_label"])
    outcome_columns = [c for c in frame if c.startswith("n_")]
    numeric = list(dict.fromkeys(
        ["wall_seconds", "reported_tokens", "llm_calls", "n_hypotheses", *QUALITY, *outcome_columns]))
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.to_csv(args.out_dir / "argo_all_runs.csv", index=False)

    observed_keys = {(str(r.mode), str(r.model_tag)) for r in frame.itertuples() if pd.notna(r.model_tag)}
    absent = [{**cell, "status": "missing_status_record"} for cell in expected_cells(args.models_tsv, args.modes)
              if (cell["mode"], cell["model_tag"]) not in observed_keys]

    complete = frame[frame.status == "complete"].copy()
    group_keys = ["mode", "model_tag", "model_label"]
    completed_per_group = complete.groupby(group_keys, dropna=False).size().rename("completed_runs")
    grouped = complete.groupby(group_keys, dropna=False)[numeric].agg(["mean", "std", "count"])
    grouped.columns = [f"{a}_{b}" for a, b in grouped.columns]
    grouped = (expected_frame[group_keys].drop_duplicates()
               .merge(grouped.reset_index(), on=group_keys, how="left")
               .merge(completed_per_group.reset_index(), on=group_keys, how="left"))
    grouped["completed_runs"] = grouped["completed_runs"].fillna(0).astype(int)
    grouped.to_csv(args.out_dir / "argo_model_summary.csv", index=False)

    payload = {
        "benchmark_root": str(args.root),
        "expected_runs": len(expected_frame),
        "observed_status_records": observed_count,
        "completed_runs": int((frame.status == "complete").sum()),
        "method_note": "Descriptive internal audit metrics; not biological correctness or an automatic winner claim.",
        "missing_or_failed": (frame.loc[frame.status != "complete",
                              ["mode", "model_tag", "status", "exit_code"]]
                              .astype(object).where(lambda x: x.notna(), None).to_dict("records") + absent),
    }
    (args.out_dir / "argo_benchmark_summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    if complete.empty:
        print(json.dumps(payload, indent=2))
        return 1

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

    modes = args.modes
    fig, axes = plt.subplots(len(modes), 1, figsize=(9, 5 * len(modes)), squeeze=False)
    for row_index, mode in enumerate(modes):
        ax = axes[row_index, 0]
        sub = complete[complete["mode"] == mode]
        means = sub.groupby("model_label")[list(QUALITY)].mean()
        if means.empty:
            ax.axis("off")
            ax.text(.5, .5, f"{mode}: no completed runs", ha="center", va="center")
            continue
        ax.imshow(means.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_yticks(range(len(means)), means.index)
        ax.set_xticks(range(len(QUALITY)), [QUALITY[k] for k in QUALITY], rotation=38, ha="right", fontsize=8)
        ax.set_title(mode, loc="left", weight="bold")
        for y in range(len(means)):
            for x in range(len(QUALITY)):
                value = means.iloc[y, x]
                if pd.notna(value):
                    ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if value < .45 else "black")
    fig.suptitle("Argo 2026: OnKoLoop frontier-model benchmark", x=.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(args.out_dir / "argo_model_benchmark.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "argo_model_benchmark.pdf", bbox_inches="tight")

    if args.compare_with_root:
        _compare_with_local(complete, args.compare_with_root, args.out_dir)

    print(json.dumps(payload, indent=2))
    return 0


def _compare_with_local(argo_complete: pd.DataFrame, cafcw_root: Path, out_dir: Path) -> None:
    """Overlay this run's completed cells against the existing cafcw2026 local-model results."""
    cafcw_csv = cafcw_root / "comparison" / "cafcw_all_runs.csv"
    if not cafcw_csv.is_file():
        print(f"--compare-with-root: no comparison CSV at {cafcw_csv}; run "
              f"generator/scripts/compare_cafcw_models.py on that root first. Skipping overlay.")
        return
    local = pd.read_csv(cafcw_csv)
    local = local[local["status"] == "complete"].copy()
    if local.empty:
        print(f"--compare-with-root: {cafcw_csv} has no completed runs. Skipping overlay.")
        return

    shared = ["mode", "model_label", "wall_seconds", "reported_tokens", *QUALITY]
    argo_side = argo_complete[shared].copy()
    argo_side["source"] = "argo_frontier"
    local_side = local[shared].copy()
    local_side["source"] = "local"
    combined = pd.concat([local_side, argo_side], ignore_index=True)
    combined.to_csv(out_dir / "argo_vs_local_all_runs.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

    modes = sorted(combined["mode"].unique())
    fig, axes = plt.subplots(len(modes), 1, figsize=(11, 5 * len(modes)), squeeze=False)
    for row_index, mode in enumerate(modes):
        ax = axes[row_index, 0]
        sub = combined[combined["mode"] == mode]
        pivot = sub.groupby(["model_label", "source"])["mean_overall_score" if "mean_overall_score" in sub
                                                        else QUALITY_FALLBACK(sub)].mean().unstack()
        pivot.plot.bar(ax=ax)
        ax.set_title(f"{mode}: local vs Argo frontier, overall score", loc="left", weight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(title="Source", frameon=False)
    fig.suptitle("Argo frontier models vs. local open-weight models", x=.01, ha="left",
                fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "argo_vs_local.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "argo_vs_local.pdf", bbox_inches="tight")
    print(f"Wrote local-vs-frontier comparison to {out_dir}")


def QUALITY_FALLBACK(frame: pd.DataFrame) -> str:
    for key in QUALITY:
        if key in frame:
            return key
    raise SystemExit("No QUALITY metric columns present to compare")


if __name__ == "__main__":
    raise SystemExit(main())
