#!/usr/bin/env python3
"""Render a deterministic association figure from the retrieved GWAS Catalog table."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import pandas as pd

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True, type=Path); ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.input, sep="\t", dtype=str).fillna("")
    frame["_p"] = pd.to_numeric(frame["pvalue"], errors="coerce")
    frame["_effect"] = pd.to_numeric(frame["or_beta"], errors="coerce")
    valid = frame[frame["_p"].gt(0)].sort_values("_p").copy()
    if valid.empty: raise SystemExit("No numeric positive p-values in retrieved association table")
    valid["_mlog10p"] = valid["_p"].map(lambda x: -math.log10(x))
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    show = valid.head(25).iloc[::-1]
    labels = [f"{r.rsid or 'variant'} · {r.region or r.mapped_gene}" for r in show.itertuples()]
    colors = ["#be4b48" if relation == "source_publication" else "#3977a8"
              for relation in show.get("relation", pd.Series("source_publication", index=show.index))]
    fig, axes = plt.subplots(1, 2, figsize=(15, max(6, .34 * len(show) + 2)))
    axes[0].barh(range(len(show)), show["_mlog10p"], color=colors)
    axes[0].set_yticks(range(len(show)), labels, fontsize=8); axes[0].axvline(-math.log10(5e-8), color="#333", ls="--", lw=1)
    axes[0].set_xlabel("−log10(P)"); axes[0].set_title("A. Paper and phenotype-matched catalog associations", loc="left", weight="bold")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="#be4b48", label="source publication"),
                            Patch(color="#3977a8", label="comparable publication")],
                   fontsize=8, loc="lower right")
    effects = show[show["_effect"].notna()]
    axes[1].axvline(1, color="#333", lw=1)
    if effects.empty:
        axes[1].axis("off"); axes[1].text(.5,.5,"No numeric OR/beta values in Catalog rows",ha="center",va="center")
    else:
        elabels = [f"{r.rsid or 'variant'} · {r.trait[:35]}" for r in effects.itertuples()]
        axes[1].scatter(effects["_effect"], range(len(effects)), color="#3977a8", s=36)
        axes[1].set_yticks(range(len(effects)), elabels, fontsize=8); axes[1].set_xlabel("Reported OR or beta")
    axes[1].set_title("B. Reported effect estimates", loc="left", weight="bold")
    fig.suptitle("GWASMeta public association-data audit", x=.01, ha="left", fontsize=17, weight="bold")
    fig.tight_layout(); target=args.out_dir/"figure2_gwas_public_associations"
    fig.savefig(target.with_suffix(".png"),dpi=300,bbox_inches="tight"); fig.savefig(target.with_suffix(".pdf"),bbox_inches="tight"); plt.close(fig)
    relations = frame.get("relation", pd.Series("source_publication", index=frame.index))
    summary={"source_table":str(args.input),"n_catalog_rows":int(len(frame)),"n_source_rows":int((relations=="source_publication").sum()),"n_comparable_rows":int((relations=="comparable_publication").sum()),"n_numeric_pvalues":int(len(valid)),"n_genomewide_significant":int((valid['_p']<=5e-8).sum()),"note":"Curated associations; comparable-publication rows are external context, not an individual-level re-analysis."}
    (args.out_dir/"figure2_gwas_public_associations.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
