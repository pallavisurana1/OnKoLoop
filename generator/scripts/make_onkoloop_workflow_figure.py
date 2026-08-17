#!/usr/bin/env python3
"""Render the general OnKoLoop architecture figure as publication-ready PNG and PDF."""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.sans-serif": ["DejaVu Sans"],
                                "pdf.fonttype": 42, "ps.fonttype": 42})
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15.5, 9)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ink, accent, pale, rule = "#15232c", "#116b71", "#eaf3f2", "#8fa5a5"
    def box(x, y, w, h, title, detail, *, edge=accent, fill="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.012",
                                    fc=fill, ec=edge, lw=1.5))
        ax.text(x+.018, y+h-.038, title, weight="bold", fontsize=13, color=ink, va="top")
        ax.text(x+.018, y+h-.09, detail, fontsize=9.7, color=ink, va="top", wrap=True, linespacing=1.35)
    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=accent, lw=1.6))
    ax.text(.04, .95, "OnKoLoop", fontsize=28, weight="bold", color=ink, va="top")
    ax.text(.04, .905, "Agentic hypothesis generation and evidence-grounded bioinformatics analysis", fontsize=14, color="#50636e", va="top")
    ax.plot([.04,.96],[.865,.865], color="#c9d3d5", lw=1)
    box(.05,.68,.16,.115,"Inputs","Paper\nPaper + data\nData + question", fill="#f7faf9")
    box(.28,.68,.17,.115,"1  Generator","Paper-only local retrieval and specialised agents generate ranked alternative hypotheses.", fill=pale)
    box(.51,.68,.17,.115,"2  Requirements","Defines the computable claim, data contract, controls, expected outputs, and limits.", fill=pale)
    box(.74,.68,.20,.115,"3  Provider","Uses local OptimusKG and verified Biomni lake first; public retrieval is logged when allowed.", fill=pale)
    arrow((.21,.738),(.28,.738)); arrow((.45,.738),(.51,.738)); arrow((.68,.738),(.74,.738))
    box(.20,.41,.22,.14,"4  Capability executor","Selects a validated local skill whose data contract fits. Example: ClawBio RNA-seq DE → QC, tables, PCA, MA, volcano, reproducibility.", fill="#f8fbfb")
    box(.50,.41,.22,.14,"5  Interpretation","Maps identifiers and pathways using local OptimusKG + Biomni resources. Ollama summarizes structured results only.", fill="#f8fbfb")
    box(.78,.41,.16,.14,"6  Literature context","Europe PMC retrieves cited context for completed public-data signals. It never changes computed statistics or verdict.", fill="#f8fbfb")
    arrow((.84,.68),(.31,.55)); arrow((.42,.48),(.50,.48)); arrow((.72,.48),(.78,.48))
    box(.28,.18,.43,.12,"Auditable report and follow-up plan","PDF/Markdown report: question, data contract, method, QC, result tables, figures, KG/lake provenance, Europe PMC citations, caveats, timing/tokens, and suggested next ClawBio skills. Follow-ups require scientist confirmation.", edge=ink, fill="#eef6f6")
    arrow((.61,.41),(.50,.30))
    ax.text(.05,.29,"Guardrails", fontsize=12, weight="bold", color=ink)
    ax.text(.05,.24,"• The analysis executor receives data + method contract, not paper conclusions.\n• KG/lake and literature provide interpretation/context—not p-values or verdict evidence.\n• Unknown analysis types stay generic until a skill contract is registered and tested.", fontsize=9.5, color=ink, va="top", linespacing=1.45)
    ax.text(.05,.06,"Figure. General OnKoLoop workflow. Solid arrows indicate the standard execution path; local resources and cited public literature are provenance-bearing context layers.", fontsize=9, color="#50636e")
    fig.tight_layout(pad=.5)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"figure0_onkoloop_workflow.{suffix}", dpi=350 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
