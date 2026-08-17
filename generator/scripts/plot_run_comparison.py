#!/usr/bin/env python3
"""Compare completed OnKoLoop runs using recorded metrics, not model prose.

Example:
  python generator/scripts/plot_run_comparison.py outputs/run_a outputs/run_b --out-dir paper_figures/comparison
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_json(path: Path) -> dict:
    try: return json.loads(path.read_text())
    except Exception: return {}


def first(root: Path, names: set[str]) -> Path | None:
    found = sorted(p for p in root.rglob("*") if p.is_file() and p.name in names)
    return found[0] if found else None


def row(path: Path) -> dict:
    root = path if path.is_dir() else path.parent
    hyp = path if path.name == "hypotheses.json" else first(root, {"hypotheses.json"})
    chain = first(root, {"chain.json"})
    local = first(root, {"local_de_manifest.json"})
    h = read_json(hyp) if hyp else {}; c = read_json(chain) if chain else {}; d = read_json(local) if local else {}
    em = (h.get("run_meta") or {}).get("execution_metrics") or {}
    timing = c.get("timing") or {}; totals = timing.get("totals") or {}
    metrics = h.get("metrics") or {}; de = d.get("group_counts") or {}
    result = first(root, {"deseq2_results.tsv"})
    n_sig = 0
    if result:
        try:
            import pandas as pd
            x = pd.read_csv(result, sep="\t"); adj = next((k for k in x.columns if k.lower() in {"padj", "fdr", "qvalue"}), None)
            n_sig = int((pd.to_numeric(x[adj], errors="coerce") <= .05).sum()) if adj else 0
        except Exception: pass
    return {"run": root.name, "path": str(root), "mode": (h.get("run_meta") or {}).get("mode") or c.get("mode", "unknown"),
            "n_hypotheses": int(metrics.get("n_hypotheses", 0)), "wall_seconds": em.get("wall_seconds") or totals.get("seconds", 0),
            "llm_calls": em.get("llm_calls") or totals.get("llm_calls", 0),
            "llm_tokens": em.get("total_reported_tokens") or totals.get("llm_tokens", 0),
            "de_features": int(d.get("n_genes", 0)), "de_fdr_significant": n_sig,
            "group_a": de.get("tumour", 0), "group_b": de.get("normal", 0),
            "method": (d.get("manifest") or {}).get("method", "")}


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("runs", nargs="+"); p.add_argument("--out-dir", required=True, type=Path); args = p.parse_args()
    rows = [row(Path(x)) for x in args.runs]; args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "run_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [r["run"] for r in rows]
    panels = [("wall_seconds", "Wall time (s)"), ("llm_tokens", "Reported LLM tokens"), ("n_hypotheses", "Hypotheses"), ("de_fdr_significant", "FDR-significant features")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.5))
    for ax, (key, title) in zip(axes, panels):
        vals = [float(r.get(key) or 0) for r in rows]
        ax.bar(range(len(rows)), vals, color="#3977a8")
        ax.set_xticks(range(len(rows)), labels, rotation=35, ha="right", fontsize=8); ax.set_title(title)
        for i, v in enumerate(vals): ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("OnKoLoop run comparison from recorded artifacts", x=.01, ha="left", weight="bold")
    fig.tight_layout(); fig.savefig(args.out_dir / "run_comparison.png", dpi=300, bbox_inches="tight"); fig.savefig(args.out_dir / "run_comparison.pdf", bbox_inches="tight")
    print(json.dumps(rows, indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
