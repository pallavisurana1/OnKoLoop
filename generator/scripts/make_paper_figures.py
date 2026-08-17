#!/usr/bin/env python3
"""Create paper figures from OnKoLoop artifacts, without model calls or hard-coded biology.

Figure 1 consumes ``hypotheses.json`` from a paper-only generation run.  Figure 2 consumes
an analysis run directory and discovers its structured metrics/results.  Labels, hypotheses,
groups, columns, and scores are taken from artifacts rather than encoded for TCGA-LUAD.

Examples:
  python generator/scripts/make_paper_figures.py hypotheses \
      --input generator/outputs/cancer/hypotheses.json --out-dir paper_figures
  python generator/scripts/make_paper_figures.py analysis \
      --run-dir outputs/luad_de_run/data+prompt/run_... --out-dir paper_figures
  python generator/scripts/make_paper_figures.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    # DejaVu Sans ships with Matplotlib and is present on headless RCC compute nodes. Naming
    # Arial as the primary family emits one findfont warning per text object when it is absent.
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.sans-serif": ["DejaVu Sans"],
                                "pdf.fonttype": 42, "ps.fonttype": 42,
                                "axes.titleweight": "bold", "figure.facecolor": "white"})
    import matplotlib.pyplot as plt
    return plt


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _short(text: str, limit: int = 64) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")


def hypothesis_figure(input_path: Path, out_dir: Path) -> dict[str, Any]:
    """Figure 1: paper -> retrieval -> agent perspectives -> ranked alternatives."""
    payload = _read_json(input_path)
    hypotheses = sorted(payload.get("hypotheses", []), key=lambda h: float(h.get("overall_score", 0)), reverse=True)
    if not hypotheses:
        raise ValueError(f"no hypotheses found in {input_path}")
    meta = payload.get("run_meta", {})
    metrics = payload.get("metrics", {})
    execution = meta.get("execution_metrics", {})
    plt = _mpl()
    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.35], width_ratios=[1.0, 1.25], hspace=.36, wspace=.32)

    ax = fig.add_subplot(grid[0, :]); ax.axis("off")
    ledger = meta.get("source_claim_ledger", []) or []
    nodes = [(0.06, "Cancer paper", "source document"), (0.265, "Hybrid retrieval", f"{meta.get('input_diagnostics', {}).get('n_retrieval_chunks', '?')} passages"),
             (0.47, "Claim ledger", f"{len(ledger)} source claims"),
             (0.675, "Domain agents", f"{len(meta.get('agents', [])) or len(set(h.get('agent', '') for h in hypotheses))} perspectives"),
             (0.88, "Comparison cards", f"{len(hypotheses)} alternatives")]
    for x, title, detail in nodes:
        ax.text(x, .56, title, ha="center", va="center", fontsize=13, weight="bold", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.6", fc="#eef3f8", ec="#385c7c", lw=1.3))
        ax.text(x, .28, detail, ha="center", va="center", fontsize=9.5, transform=ax.transAxes)
    for x in (.15, .355, .56, .765):
        ax.annotate("", xy=(x + .055, .56), xytext=(x, .56), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="#385c7c", lw=1.4))
    ax.set_title("A. Paper-grounded alternative-hypothesis generation", loc="left", weight="bold", fontsize=14)

    ax = fig.add_subplot(grid[1, 0])
    show = hypotheses[:8]
    labels = [f"H{i + 1}: {_short(h.get('statement', ''), 44)}" for i, h in enumerate(show)]
    scores = [float(h.get("overall_score", 0)) for h in show]
    colors = ["#2b6f9f" if i == 0 else "#80aeca" for i in range(len(show))]
    ax.barh(range(len(show)), scores[::-1], color=colors[::-1])
    ax.set_yticks(range(len(show)), labels[::-1], fontsize=8)
    ax.set_xlim(0, max(1.0, max(scores) * 1.12))
    ax.set_xlabel("configuration-weighted ranking score")
    ax.set_title("B. Ranked alternative hypotheses", loc="left", weight="bold")
    for y, value in enumerate(scores[::-1]): ax.text(value + .015, y, f"{value:.2f}", va="center", fontsize=8)

    ax = fig.add_subplot(grid[1, 1])
    dimensions = [("Novelty", "mean_novelty"), ("Feasibility", "mean_feasibility"), ("Support", "mean_support"),
                  ("Falsifiability", "mean_falsifiability"), ("Specificity", "mean_specificity"),
                  ("Claim linkage", "source_claim_link_rate"), ("Comparison gate", "comparison_gate_pass_rate")]
    vals = [float(metrics.get(key, 0)) for _, key in dimensions]
    ax.bar(range(len(vals)), vals, color="#4f8f70")
    ax.set_ylim(0, 1); ax.set_xticks(range(len(vals)), [x[0] for x in dimensions], rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("mean audit score")
    token_text = "not reported" if not execution.get("total_reported_tokens") else f"{execution['total_reported_tokens']:,} reported tokens"
    ax.set_title(f"C. Run audit: {execution.get('wall_seconds', 'n/a')} s; {token_text}", loc="left", weight="bold", fontsize=10)
    fig.suptitle("OnKoLoop paper-only hypothesis generation", x=.01, ha="left", fontsize=17, weight="bold")
    target = out_dir / "figure1_hypothesis_generation"
    _save(fig, target); plt.close(fig)
    return {"png": str(target.with_suffix('.png')), "pdf": str(target.with_suffix('.pdf')), "n_hypotheses": len(hypotheses)}


def _first(root: Path, names: tuple[str, ...]) -> Path | None:
    matches = [p for p in root.rglob("*") if p.is_file() and p.name.lower() in names]
    return sorted(matches)[0] if matches else None


def _result_columns(frame) -> tuple[str | None, str | None]:
    columns = {str(c).lower().replace("_", ""): str(c) for c in frame.columns}
    lfc = next((original for lowered, original in columns.items()
                if lowered in {"log2foldchange", "log2fc", "logfc", "log2 fold change"}), None)
    adjusted = next((original for lowered, original in columns.items()
                     if lowered in {"padj", "fdr", "adjusted pvalue", "adjusted p value", "qvalue", "q value"}), None)
    return lfc, adjusted


def _pathway_panel(ax, table_path: Path | None, direction: str) -> dict[str, int]:
    """Draw a direction-specific pathway panel from a completed local-only enrichment table."""
    import pandas as pd
    import numpy as np
    if not table_path or not table_path.exists() or table_path.stat().st_size == 0:
        ax.axis("off")
        ax.text(.5, .5, f"{direction.title()} pathway enrichment\nunavailable (no verified local gene-set resource)",
                ha="center", va="center", fontsize=9, transform=ax.transAxes)
        return {"n_pathways": 0, "n_fdr_significant": 0}
    try:
        frame = pd.read_csv(table_path, sep="\t")
    except Exception:
        frame = pd.DataFrame()
    if frame.empty or not {"pathway", "padj"}.issubset(frame.columns):
        ax.axis("off")
        ax.text(.5, .5, f"No enriched {direction} pathways", ha="center", va="center", transform=ax.transAxes)
        return {"n_pathways": 0, "n_fdr_significant": 0}
    frame["padj"] = pd.to_numeric(frame["padj"], errors="coerce")
    show = frame.sort_values("padj").head(8).iloc[::-1]
    values = -np.log10(show["padj"].clip(lower=np.finfo(float).tiny, upper=1))
    color = "#be4b48" if direction == "upregulated" else "#3f7cac"
    ax.barh(range(len(show)), values, color=color)
    ax.set_yticks(range(len(show)), [_short(x, 43) for x in show["pathway"].astype(str)], fontsize=7.5)
    ax.axvline(-math.log10(.05), color="#555", lw=.7, ls="--")
    ax.set_xlabel("−log10 FDR")
    ax.set_title(f"{direction.title()} gene pathways", loc="left", weight="bold", fontsize=10)
    return {"n_pathways": int(len(frame)), "n_fdr_significant": int((frame["padj"] <= .05).sum())}


def analysis_figure(run_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Figure 2: question -> DE -> local annotation -> direction-specific pathways."""
    import pandas as pd
    result_file = _first(run_dir, ("deseq2_results.tsv", "results.tsv", "result.tsv"))
    manifest_file = _first(run_dir, ("local_de_manifest.json",))
    pathway_file = _first(run_dir, ("pathway_enrichment.json",))
    chain_file = _first(run_dir, ("chain.json",))
    manifest = _read_json(manifest_file) if manifest_file else {}
    pathway = _read_json(pathway_file) if pathway_file else {}
    chain = _read_json(chain_file) if chain_file else {}
    if not result_file:
        raise ValueError(f"no tabular analysis result found under {run_dir}")
    frame = pd.read_csv(result_file, sep="\t")
    lfc, adjusted = _result_columns(frame)
    if not lfc or not adjusted:
        raise ValueError(f"cannot identify log-fold-change and adjusted-p columns in {result_file.name}: {list(frame.columns)}")
    import numpy as np
    q = pd.to_numeric(frame[adjusted], errors="coerce").clip(lower=np.finfo(float).tiny, upper=1)
    effect = pd.to_numeric(frame[lfc], errors="coerce")
    significant = (q <= .05) & effect.notna()
    plt = _mpl()
    fig = plt.figure(figsize=(15, 11.5))
    grid = fig.add_gridspec(3, 2, height_ratios=[.60, 1.15, 1.15], hspace=.42, wspace=.46)
    ax = fig.add_subplot(grid[0, :]); ax.axis("off")
    query = str(chain.get("central_claim") or chain.get("prompt") or "User-specified analysis question")
    groups = manifest.get("group_counts", {})
    group_text = ", ".join(f"{k}={v}" for k, v in groups.items() if isinstance(v, (int, float))) or "group counts in manifest"
    method = manifest.get("manifest", {}).get("method") or manifest.get("method") or "discovered local analysis"
    annotation = pathway.get("annotation") or {}
    items = [("Question", _short(query, 120)), ("Resolved method", method),
             ("Observed evidence", f"{len(frame):,} features; {int(significant.sum()):,} FDR-significant; {annotation.get('mapped_gene_symbols', 0):,} KG-mapped")]
    for x, (title, detail) in zip((.08, .43, .78), items):
        ax.text(x, .58, title, ha="center", va="center", weight="bold", fontsize=12, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=.5", fc="#f3f6ee", ec="#527a52", lw=1.2))
        ax.text(x, .24, detail, ha="center", va="center", fontsize=9, wrap=True, transform=ax.transAxes)
    ax.annotate("", xy=(.32, .58), xytext=(.19, .58), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=1.3, color="#527a52"))
    ax.annotate("", xy=(.67, .58), xytext=(.54, .58), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=1.3, color="#527a52"))
    ax.set_title("A. Question-driven local analysis", loc="left", weight="bold", fontsize=14)

    ax = fig.add_subplot(grid[1, 0])
    ax.scatter(effect[~significant], -np.log10(q[~significant]), s=4, c="#aeb9c2", alpha=.35, rasterized=True, label="not FDR-significant")
    ax.scatter(effect[significant], -np.log10(q[significant]), s=5, c="#be4b48", alpha=.6, rasterized=True, label="FDR ≤ 0.05")
    ax.axvline(0, color="#555", lw=.7); ax.axhline(-math.log10(.05), color="#555", lw=.7, ls="--")
    ax.set_xlabel(lfc); ax.set_ylabel(f"−log10({adjusted})"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("B. Data-derived differential-expression evidence", loc="left", weight="bold")

    ax = fig.add_subplot(grid[1, 1])
    ordered = frame.assign(_q=q, _effect=effect).sort_values("_q").head(12)
    gene = next((c for c in frame.columns if str(c).lower() in {"gene", "gene_id", "symbol"}), frame.columns[0])
    ax.barh(range(len(ordered)), ordered["_effect"].iloc[::-1], color=["#be4b48" if x >= 0 else "#3f7cac" for x in ordered["_effect"].iloc[::-1]])
    ax.set_yticks(range(len(ordered)), [_short(x, 24) for x in ordered[gene].astype(str).iloc[::-1]], fontsize=8)
    ax.axvline(0, color="#555", lw=.7); ax.set_xlabel(lfc)
    ax.set_title(f"C. Top features by {adjusted}", loc="left", weight="bold")
    directions = pathway.get("directions") or {}
    up_path = Path(directions.get("upregulated", {}).get("table", "")) if directions.get("upregulated", {}).get("table") else None
    down_path = Path(directions.get("downregulated", {}).get("table", "")) if directions.get("downregulated", {}).get("table") else None
    up_summary = _pathway_panel(fig.add_subplot(grid[2, 0]), up_path, "upregulated")
    down_summary = _pathway_panel(fig.add_subplot(grid[2, 1]), down_path, "downregulated")
    fig.suptitle(f"OnKoLoop data-analysis result: {group_text}", x=.01, ha="left", fontsize=17, weight="bold")
    target = out_dir / "figure2_question_driven_analysis"
    _save(fig, target); plt.close(fig)
    summary = {"result_file": str(result_file), "method": method, "n_features": int(len(frame)),
               "n_fdr_significant": int(significant.sum()), "group_counts": groups,
               "effect_column": lfc, "adjusted_p_column": adjusted,
               "annotation": annotation, "upregulated_pathways": up_summary,
               "downregulated_pathways": down_summary}
    (out_dir / "figure2_analysis_metrics.json").write_text(json.dumps(summary, indent=2))
    return {"png": str(target.with_suffix('.png')), "pdf": str(target.with_suffix('.pdf')), **summary}


def self_test() -> None:
    """Make synthetic artifacts only to test rendering; no LLM and no biology claims."""
    import pandas as pd
    import numpy as np
    root = Path(tempfile.mkdtemp(prefix="onkoloop_figures_"))
    try:
        h = root / "hypotheses.json"
        h.write_text(json.dumps({"run_meta": {"input_diagnostics": {"n_retrieval_chunks": 9}, "agents": [{"name": "Cancer Biologist"}], "execution_metrics": {"wall_seconds": 12.4, "total_reported_tokens": 321}}, "metrics": {"mean_novelty": .6, "mean_feasibility": .7, "mean_support": .5, "mean_falsifiability": .8, "mean_specificity": .6, "mean_evidence_coverage": .7}, "hypotheses": [{"statement": "Alternative cancer mechanism one", "overall_score": .73}, {"statement": "Alternative cancer mechanism two", "overall_score": .61}]}))
        run = root / "run" / "analysis"; run.mkdir(parents=True)
        rng = np.random.default_rng(7)
        pd.DataFrame({"gene": [f"GENE{i}" for i in range(100)], "log2FoldChange": rng.normal(0, 1, 100), "padj": rng.uniform(0, 1, 100)}).to_csv(run / "deseq2_results.tsv", sep="\t", index=False)
        (run / "local_de_manifest.json").write_text(json.dumps({"group_counts": {"tumour": 10, "normal": 8}, "manifest": {"method": "pydeseq2"}}))
        out = root / "figures"; hypothesis_figure(h, out); analysis_figure(root / "run", out)
        images = [out / "figure1_hypothesis_generation.png", out / "figure2_question_driven_analysis.png"]
        summary = out / "figure2_analysis_metrics.json"
        if not (all(p.exists() and p.stat().st_size > 1000 for p in images) and summary.exists()):
            raise RuntimeError("figure self-test did not create expected artifacts")
        print(f"self-test OK: {out}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="command")
    h = sub.add_parser("hypotheses"); h.add_argument("--input", required=True, type=Path); h.add_argument("--out-dir", required=True, type=Path)
    a = sub.add_parser("analysis"); a.add_argument("--run-dir", required=True, type=Path); a.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.self_test: self_test(); return 0
    if args.command == "hypotheses": print(json.dumps(hypothesis_figure(args.input, args.out_dir), indent=2)); return 0
    if args.command == "analysis": print(json.dumps(analysis_figure(args.run_dir, args.out_dir), indent=2)); return 0
    parser.error("choose hypotheses, analysis, or --self-test")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
