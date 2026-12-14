#!/usr/bin/env python3
"""Publication figures from collect.py tables: 180 mm wide, 6-7.5 pt sans-serif, vector PDF + 600 dpi PNG.

  python make_figures.py --tables <dir> --out manuscript/figures [--local-model K --frontier-model K]
                         [--reference-model K] [--scifact-models K1,K2] [--with-rationale] [--only 1,2,...]

figure1_workflow           workflow (snake layout), model back-ends, proposed vs executed
figure2_scifact            a macro F1; b per-relation F1; c confusion matrices; (d rationale F1)
figure3_hypotheses         per paper: grounding, testability, controls, distinction, expert usefulness
figure3b_benchmarks        P-Bench (all vs BioDSA tasks), BioDSA-1K hypothesis validation, BiomniBench-DA
figure4_matched_examples   local vs frontier hypothesis for the same source claim
figure5_validation         claims vs OptimusKG / Harmonizome / Europe PMC; hypotheses on confirmed claims
figure6_reasoning_map_*    evidence -> source claims -> hypotheses -> confounder / decisive test
figureS1_compute           optional (--only S1): runtime by stage, tokens, GPU-hours
Titles and notes are written to figure_captions.md instead of inside the figures.
Font: first available of $MS_FONT, Arial, Helvetica, Liberation Sans, Nimbus Sans, DejaVu Sans.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

W = 7.09  # 180 mm double-column width (inches)
GROUP_COLORS = {"local": "#2f6f9f", "open_hosted": "#3f8f6b", "frontier": "#c4672b", "": "#7a7a7a"}
GROUP_NAMES = {"local": "Local (Randi GPUs)", "open_hosted": "Open, hosted (NIM / OpenRouter)",
               "frontier": "Frontier (OpenRouter)"}
GROUP_ORDER = {"local": 0, "open_hosted": 1, "frontier": 2}
PAPER_NAMES = {"ido1": "IDO1 inhibition (epacadostat, ovarian cancer)", "neoantigen": "Neoantigen study"}
STATUS_COLORS = {"confirmed": "#2e7d4f", "partial": "#d9a227", "contradicted": "#b4483c", "not_found": "#c3c7cc"}
STATUS_NAMES = {"confirmed": "Confirmed", "partial": "Partial", "contradicted": "Contradicted", "not_found": "Nothing found"}
INK, MUTED, RULE = "#1b262c", "#5b6b73", "#d5dade"
CAPTIONS: Dict[str, str] = {}


# ----------------------------------------------------------------------------- style
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in [os.getenv("MS_FONT"), "Arial", "Helvetica", "Liberation Sans", "Nimbus Sans",
                         "DejaVu Sans"] if f and f in have] or ["DejaVu Sans"]
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fonts, "font.size": 7, "axes.titlesize": 7.5,
        "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 4, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False, "legend.handlelength": 1.2,
        "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2, "lines.linewidth": 1.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 150,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "figure.facecolor": "white",
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    })
    import matplotlib.pyplot as plt
    return plt


def save(fig, out: Path, name: str, table: Optional[pd.DataFrame] = None, caption: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    if table is not None:
        table.to_csv(out / f"{name}.csv", index=False)
    if caption:
        CAPTIONS[name] = caption
    print(f"  wrote {name}.pdf/.png" + (" + .csv" if table is not None else ""))


def read(tables: Path, name: str) -> pd.DataFrame:
    path = tables / name
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def order_models(df: pd.DataFrame, by: Optional[str] = None) -> List[str]:
    meta = df.drop_duplicates("model").set_index("model")
    def k(m):
        g = GROUP_ORDER.get(str(meta.loc[m, "group"]) if "group" in meta else "", 9)
        v = -float(meta.loc[m, by]) if by and by in meta and pd.notna(meta.loc[m, by]) else 0
        return (g, v, m)
    return sorted(meta.index, key=k)


def label_map(df: pd.DataFrame) -> Dict[str, str]:
    if "label" not in df:
        return {m: m for m in df["model"].unique()}
    return dict(zip(df["model"], df["label"].fillna(df["model"])))


def color_map(df: pd.DataFrame) -> Dict[str, str]:
    g = dict(zip(df["model"], df["group"].fillna(""))) if "group" in df else {}
    return {m: GROUP_COLORS.get(str(g.get(m, "")), "#7a7a7a") for m in df["model"].unique()}


def group_handles(groups: Sequence[str]):
    from matplotlib.patches import Patch
    return [Patch(color=GROUP_COLORS[g], label=GROUP_NAMES[g]) for g in GROUP_ORDER if g in set(groups)]


def boot_ci(values: Sequence[float], n: int = 2000, seed: int = 11):
    vals = [float(v) for v in values if pd.notna(v)]
    if not vals:
        return (math.nan, math.nan, math.nan)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return (sum(vals) / len(vals), means[int(0.025 * n)], means[int(0.975 * n) - 1])


def wilson(k: float, n: float, z: float = 1.96):
    if not n:
        return (math.nan, math.nan, math.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0, c - h), min(1, c + h))


def chars(width_in: float, fs: float) -> int:
    """Characters per line for a sans-serif font of size fs (pt) in a column width_in wide."""
    return max(8, int(width_in / (0.5 * fs / 72)))


def wrap(text, width: int, lines: Optional[int] = None) -> str:
    text = " ".join(str(text if text is not None and not (isinstance(text, float) and math.isnan(text)) else "").split())
    out = textwrap.wrap(text, width) or ["—"]
    if lines and len(out) > lines:
        out = out[:lines]; out[-1] = out[-1].rstrip(" ,.;") + "…"
    return "\n".join(out)


def lh(fs: float) -> float:
    return fs * 1.28 / 72  # line height in inches


def nlines(s: str) -> int:
    return s.count("\n") + 1


def canvas(plt, h: float):
    """Figure with one full-size axes whose data units are inches (for text-heavy layouts)."""
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def rbox(ax, x, y_top, w, h, ec, fc="white", ls="-", lw=0.8):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y_top - h), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=ec, lw=lw, ls=ls))


def dot_ci(ax, x, y, lo, hi, color, hollow=False, ms=3.6, marker="o"):
    if math.isnan(x):
        return
    ax.errorbar(x, y, xerr=[[max(0, x - lo)], [max(0, hi - x)]], fmt=marker, ms=ms, color=color, capsize=1.6,
                elinewidth=0.7, capthick=0.7, mfc="white" if hollow else color, mew=0.8, zorder=3)


# ----------------------------------------------------------------------------- figure 1
def figure1(out: Path, registry: Optional[Path]) -> None:
    plt = mpl()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import common
        reg = common.load_registry(registry)
        by_group = {g: [m.label for m in reg.values() if m.group == g] for g in GROUP_ORDER}
    except Exception:
        by_group = {"local": ["Ollama models"], "open_hosted": ["NIM / OpenRouter"], "frontier": ["Claude, GPT, Gemini"]}
    steps = [("1  Paper / data", "PDF text with sections and pages; optional data tables"),
             ("2  Claim ledger", "Source claims quoted verbatim with page provenance (C1, C2, …)"),
             ("3  Retrieval", "Local passages, Europe PMC and Semantic Scholar context"),
             ("4  Hypotheses", "Domain agents pose competing claim vs. alternative with a decisive test"),
             ("5  Critical review", "Fixed independent judge scores; gate rejects weak cards"),
             ("6  Analysis contracts", "Data, controls, expected outputs and failure criteria"),
             ("7  Optional execution", "Runs only with data and a validated skill; otherwise 'proposed'"),
             ("8  Reports", "Ranked cards, evidence map, contracts, runtime and tokens")]
    left_w, gap, colgap = 4.95, 0.16, 0.22
    bw = (left_w - 3 * gap) / 4
    fs_t, fs_b, pad = 7, 6.2, 0.07
    body_w = chars(bw - 2 * pad, fs_b)
    bodies = [wrap(b, body_w) for _, b in steps]
    bh = pad + lh(fs_t) + 0.03 + max(nlines(b) for b in bodies) * lh(fs_b) + pad
    rgap = 0.30
    x0 = 0.02 + left_w + colgap; cw = W - x0 - 0.03
    sub = {"local": "Ollama on allocated Slurm GPUs; data stay on the cluster",
           "open_hosted": "Open weights served by API", "frontier": "Proprietary models via API"}
    cards = []
    for g in GROUP_ORDER:
        names = wrap(", ".join(by_group.get(g) or ["—"]), chars(cw - 2 * pad, 6), 3)
        subt = wrap(sub[g], chars(cw - 2 * pad, 5.8))
        cards.append((g, names, subt, pad + lh(6.8) + nlines(subt) * lh(5.8) + 0.02 + nlines(names) * lh(6) + pad))
    right_h = lh(7) + lh(6) + 0.06 + sum(c[3] for c in cards) + 0.06 * (len(cards) - 1)
    left_h = 2 * bh + rgap + 0.09 + lh(6) + 0.06 + 0.05
    H = 0.06 + max(left_h, right_h) + 0.03
    fig, ax = canvas(plt, H)
    accent, opt = "#14676c", "#c4672b"
    tops = [H - 0.06, H - 0.06 - bh - rgap]
    for i, ((title, _), body) in enumerate(zip(steps, bodies)):
        row, k = divmod(i, 4)
        col = k if row == 0 else 3 - k  # snake: second row runs right to left
        x, yt = 0.02 + col * (bw + gap), tops[row]
        optional = "Optional" in title
        rbox(ax, x, yt, bw, bh, opt if optional else accent, fc="#fbf2ea" if optional else "#eef5f5",
             ls=(0, (3, 2)) if optional else "-")
        ax.text(x + pad, yt - pad, title, fontsize=fs_t, weight="bold", va="top")
        ax.text(x + pad, yt - pad - lh(fs_t) - 0.03, body, fontsize=fs_b, va="top", linespacing=1.15, color=INK)
        if i < 7:
            ls = (0, (3, 2)) if "Optional" in title or "Optional" in steps[i + 1][0] else "-"
            color = opt if ls != "-" else accent
            if k < 3:
                y = yt - bh / 2
                xa0, xa1 = (x + bw, x + bw + gap) if row == 0 else (x, x - gap)
                ax.annotate("", xy=(xa1, y), xytext=(xa0, y), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color,
                                                                             ls=ls, mutation_scale=7, shrinkA=0, shrinkB=0))
            else:  # turn down at the end of row 1
                xm = x + bw / 2
                ax.annotate("", xy=(xm, tops[1]), xytext=(xm, yt - bh), arrowprops=dict(
                    arrowstyle="-|>", lw=0.8, color=color, mutation_scale=7, shrinkA=0, shrinkB=0))
    ybot = tops[1] - bh
    ax.text(0.02, ybot - 0.09, "Traceability: claim ID → evidence → hypothesis card → contract → report.",
            fontsize=6, color=MUTED, style="italic", va="top")
    yl = ybot - 0.09 - lh(6) - 0.06
    ax.plot([0.02, 0.27], [yl] * 2, color=accent, lw=0.8)
    ax.text(0.31, yl, "always run (proposed)", fontsize=6, va="center", color=MUTED)
    ax.plot([1.55, 1.8], [yl] * 2, color=opt, lw=0.8, ls=(0, (3, 2)))
    ax.text(1.84, yl, "executed only if eligible", fontsize=6, va="center", color=MUTED)
    # model back-ends column
    ax.text(x0, H - 0.06, "Interchangeable model back-ends", fontsize=fs_t, weight="bold", va="top")
    ax.text(x0, H - 0.06 - lh(fs_t), "same prompts, decoding and fixed judge", fontsize=6, color=MUTED, va="top")
    y = H - 0.06 - lh(fs_t) - lh(6) - 0.06
    for g, names, subt, need in cards:
        rbox(ax, x0, y, cw, need, GROUP_COLORS[g], fc="white", lw=0.9)
        ax.text(x0 + pad, y - pad, GROUP_NAMES[g], fontsize=6.8, weight="bold", color=GROUP_COLORS[g], va="top")
        ax.text(x0 + pad, y - pad - lh(6.8), subt, fontsize=5.8, color=MUTED, va="top", linespacing=1.1)
        ax.text(x0 + pad, y - pad - lh(6.8) - nlines(subt) * lh(5.8) - 0.02, names, fontsize=6, va="top",
                linespacing=1.12)
        y -= need + 0.06
    save(fig, out, "figure1_workflow", caption=(
        "OnKoLoop workflow. A paper (and optional data) is converted into a quoted source-claim ledger; retrieval "
        "adds local passages and independent literature; domain agents propose competing hypotheses with a decisive "
        "test; a fixed independent judge reviews them; analysis contracts specify how each could be tested; "
        "execution happens only when data and a validated skill exist (dashed), otherwise the test is reported as "
        "proposed. Any of the model back-ends on the right can drive the same pipeline."))
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 2
def figure2(tables: Path, out: Path, picks: Optional[List[str]], with_rationale: bool) -> None:
    df = read(tables, "scifact.csv")
    if df.empty:
        print("  skip figure2: no scifact.csv"); return
    conf = json.loads((tables / "scifact_confusion.json").read_text())
    plt = mpl()
    order = order_models(df, "macro_f1"); labels, colors = label_map(df), color_map(df)
    d = df.set_index("model").loc[order]
    if not picks:
        best = lambda g: next((m for m in d.sort_values("macro_f1", ascending=False).index if d.loc[m, "group"] == g), None)
        picks = [m for m in (best("local"), best("frontier") or best("open_hosted")) if m]
    picks = [m for m in picks if m in conf][:2]
    n = len(order)
    ncm = len(picks)
    widths = [1.0, 1.25] + ([0.62] * ncm) + ([0.8] if with_rationale else [])
    H = max(1.9, 0.14 * n + 0.75)
    fig = plt.figure(figsize=(W, H), layout="constrained")
    gs = fig.add_gridspec(1, len(widths), width_ratios=widths)
    ys = list(range(n))[::-1]
    ax = fig.add_subplot(gs[0, 0])
    ax.barh(ys, d["macro_f1"], color=[colors[m] for m in order], height=0.68)
    for y, v in zip(ys, d["macro_f1"]):
        ax.text(v + 0.015, y, f"{v:.2f}", va="center", fontsize=6)
    ax.set_yticks(ys, [labels[m] for m in order]); ax.set_xlim(0, 1.08); ax.set_xticks([0, .5, 1])
    ax.set_xlabel("Macro F1"); ax.set_title("a"); ax.tick_params(axis="y", length=0)
    ax = fig.add_subplot(gs[0, 1])
    classes = [("SUPPORT", "Support", "#3b7d4f"), ("CONTRADICT", "Contradiction", "#b4483c"),
               ("NOT_ENOUGH_INFO", "Insufficient evidence", "#8a9099")]
    bw = 0.26
    for j, (c, name, col) in enumerate(classes):
        ax.barh([y + (1 - j) * bw for y in ys], d[f"{c}_f1"], height=bw * 0.95, color=col, label=name)
    ax.set_yticks(ys, []); ax.set_xlim(0, 1.0); ax.set_xticks([0, .5, 1]); ax.set_xlabel("F1 by evidence relation")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6, columnspacing=0.8)
    ax.set_title("b", pad=12); ax.tick_params(axis="y", length=0)
    for k, m in enumerate(picks):
        ax = fig.add_subplot(gs[0, 2 + k])
        mat = conf[m]["matrix"]; tot = [sum(r) or 1 for r in mat]; norm = [[v / t for v in r] for r, t in zip(mat, tot)]
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        short = ["S", "C", "NEI"]
        ax.set_xticks(range(3), short); ax.set_yticks(range(3), short if k == 0 else [])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Gold" if k == 0 else "")
        ax.spines[:].set_visible(False); ax.tick_params(length=0)
        for i in range(3):
            for jj in range(3):
                ax.text(jj, i, f"{mat[i][jj]}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i][jj] > 0.55 else INK)
        ax.set_title(("c  " if k == 0 else "") + wrap(labels.get(m, m), 16, 2), fontsize=6.3)
    if with_rationale:
        ax = fig.add_subplot(gs[0, -1])
        ax.barh(ys, d["rationale_f1"], color=[colors[m] for m in order], height=0.68)
        ax.set_yticks(ys, []); ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_xlabel("Rationale F1")
        ax.set_title("d"); ax.tick_params(axis="y", length=0)
    fig.legend(handles=group_handles(d["group"]), loc="outside lower left", ncol=3, fontsize=6)
    save(fig, out, "figure2_scifact", df, caption=(
        f"Scientific claim verification on SciFact (dev set, {int(d['n_pairs'].max())} claim–abstract pairs, oracle "
        "abstracts). a, Macro F1 over SUPPORT / CONTRADICT / NOT ENOUGH INFO. b, F1 for each evidence relation. "
        "c, Confusion matrices (counts) for the best local and best hosted model. Unparseable outputs count as "
        "NOT ENOUGH INFO." + (" d, Rationale-sentence F1 for correctly labelled pairs." if with_rationale else "")))
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 3
METRICS3 = [("grounding", "Grounding"), ("testability", "Testability"), ("controls", "Controls"),
            ("distinction", "Distinction from\nsource claim"), ("expert_overall_priority", "Expert usefulness\n(1–5)")]


def figure3(tables: Path, out: Path) -> None:
    df = read(tables, "hypotheses.csv")
    if df.empty:
        print("  skip figure3: no hypotheses.csv"); return
    plt = mpl()
    metrics = [(c, n) for c, n in METRICS3 if c in df and df[c].notna().any()]
    papers = [p for p in ("ido1", "neoantigen") if p in set(df["paper"])] + sorted(set(df["paper"]) - {"ido1", "neoantigen"})
    order = order_models(df); labels, colors = label_map(df), color_map(df)
    n = len(order)
    hp = 0.13 * n + 0.55
    fig = plt.figure(figsize=(W, hp * len(papers) + 0.55), layout="constrained")
    subs = fig.subfigures(len(papers), 1, hspace=0.02, height_ratios=[hp + 0.28] + [hp] * (len(papers) - 1)) \
        if len(papers) > 1 else [fig]
    rows = []
    for pi, (paper, sf) in enumerate(zip(papers, subs)):
        axes = sf.subplots(1, len(metrics), sharey=True)
        axes = axes if hasattr(axes, "__len__") else [axes]
        sub = df[df["paper"] == paper]
        for j, (col, name) in enumerate(metrics):
            ax = axes[j]
            for yi, m in enumerate(order[::-1]):
                vals = sub.loc[sub["model"] == m, col]
                mean, lo, hi = boot_ci(vals)
                rows.append({"paper": paper, "model": m, "metric": col, "mean": mean, "ci_low": lo, "ci_high": hi,
                             "n_hypotheses": int(vals.notna().sum()),
                             "n_reps": int(sub.loc[sub["model"] == m, "rep"].nunique())})
                dot_ci(ax, mean, yi, lo, hi, colors[m])
            ax.set_yticks(range(n), [labels[m] for m in order[::-1]])
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(-0.6, n - 0.4)
            if col.startswith("expert_"):
                ax.set_xlim(1, 5); ax.set_xticks([1, 3, 5])
            else:
                ax.set_xlim(0, 1.02); ax.set_xticks([0, 0.5, 1])
            ax.grid(axis="x", color="#ececec", lw=0.5); ax.set_axisbelow(True)
            if pi == 0:
                ax.set_title(name, loc="center", fontsize=6.8, weight="normal")
        sf.suptitle(f"{'ab'[pi] if pi < 2 else chr(97 + pi)}  {PAPER_NAMES.get(paper, paper)}", x=0.0, ha="left",
                    fontsize=7.5, weight="bold")
    fig.legend(handles=group_handles(df["group"]), loc="outside lower center", ncol=3, fontsize=6)
    save(fig, out, "figure3_hypotheses", pd.DataFrame(rows), caption=(
        "Hypothesis generation on two oncology papers (a, IDO1; b, neoantigen). Points are means over all ranked "
        "hypotheses from all replicate runs; bars are 95% bootstrap confidence intervals. Grounding combines a "
        "linked source claim with retrieved-evidence coverage; testability and controls are audit heuristics; "
        "distinction is 1 − lexical overlap with the cited source claim; expert usefulness is the blinded "
        "overall-priority rating. Two papers support a focused comparison, not generalization."))
    plt.close(fig)


def figure3b(tables: Path, out: Path) -> None:
    pb, dsa, bio = read(tables, "pbench.csv"), read(tables, "biodsa1k.csv"), read(tables, "biomni.csv")
    panels = [(t, name) for t, name in ((pb, "pbench"), (dsa, "biodsa"), (bio, "biomni")) if not t.empty]
    if not panels:
        print("  skip figure3b: no benchmark tables"); return
    plt = mpl()
    allm = pd.concat([t[["model", "label", "group"]] for t, _ in panels]).drop_duplicates("model")
    order = order_models(allm); labels, colors = label_map(allm), color_map(allm)
    n = len(order)
    fig = plt.figure(figsize=(W, max(1.7, 0.14 * n + 0.8)), layout="constrained")
    axes = fig.subplots(1, len(panels), sharey=True)
    axes = axes if hasattr(axes, "__len__") else [axes]
    rows = []
    for k, ((t, name), ax) in enumerate(zip(panels, axes)):
        for yi, m in enumerate(order[::-1]):
            if name == "pbench":
                for scope, off, hollow in (("all", 0.14, False), ("biodsa", -0.14, True)):
                    r = t[(t.model == m) & (t.scope == scope)]
                    if r.empty:
                        continue
                    r = r.iloc[0]; p, lo, hi = wilson(r["accuracy_all_tasks"] * r["n_tasks"], r["n_tasks"])
                    dot_ci(ax, p, yi + off, lo, hi, colors[m], hollow=hollow)
                    rows.append({"benchmark": "P-Bench", "scope": scope, "model": m, "value": p, "ci_low": lo,
                                 "ci_high": hi, "n": r["n_tasks"]})
            elif name == "biodsa":
                r = t[t.model == m]
                if r.empty:
                    continue
                r = r.iloc[0]; p, lo, hi = wilson(r["accuracy"] * r["n_tasks"], r["n_tasks"])
                dot_ci(ax, p, yi, lo, hi, colors[m])
                rows.append({"benchmark": "BioDSA-1K", "scope": "all", "model": m, "value": p, "ci_low": lo, "ci_high": hi,
                             "n": r["n_tasks"], "type_i_error": r.get("type_i_error"), "type_ii_error": r.get("type_ii_error")})
            else:
                r = t[t.model == m]
                if r.empty or pd.isna(r.iloc[0]["mean_score"]):
                    continue
                r = r.iloc[0]
                dot_ci(ax, r["mean_score"], yi, r["ci_low"], r["ci_high"], colors[m])
                rows.append({"benchmark": "BiomniBench-DA", "scope": "all", "model": m, "value": r["mean_score"],
                             "ci_low": r["ci_low"], "ci_high": r["ci_high"], "n": r["n_scored"]})
        ax.set_yticks(range(n), [labels[m] for m in order[::-1]]); ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, n - 0.4); ax.grid(axis="x", color="#ececec", lw=0.5); ax.set_axisbelow(True)
        letter = "abc"[k]
        if name == "pbench":
            ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_xlabel("Decision accuracy")
            ax.set_title(f"{letter}  P-Bench")
            ax.plot([], [], "o", color=INK, ms=3.5, label="all tasks")
            ax.plot([], [], "o", color=INK, mfc="white", ms=3.5, label="BioDSA tasks")
            ax.legend(loc="lower left", fontsize=6)
        elif name == "biodsa":
            ax.set_xlim(0, 1); ax.set_xticks([0, .5, 1]); ax.set_xlabel("Decision accuracy")
            ax.set_title(f"{letter}  BioDSA-1K")
        else:
            ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_xlabel("Rubric score")
            ax.set_title(f"{letter}  BiomniBench-DA")
    fig.legend(handles=group_handles(allm["group"]), loc="outside lower center", ncol=3, fontsize=6)
    judge = str(bio["judge"].dropna().iloc[0]).split("/")[-1] if not bio.empty and bio["judge"].notna().any() else "the fixed judge"
    parts = []
    if not pb.empty:
        parts.append("P-Bench reject / fail-to-reject agreement with the reference decision over all tasks (filled) "
                     "and BioDSA-derived tasks (open); failed analyses count as wrong; 95% Wilson intervals")
    if not dsa.empty:
        parts.append("BioDSA-1K hypothesis-validation accuracy (supported / not supported / not verifiable) on "
                     "cBioPortal cohorts; 95% Wilson intervals; type I/II error rates are in the .csv")
    if not bio.empty:
        parts.append(f"BiomniBench-DA rubric scores graded by {judge} (bootstrap 95% CI); an approximation, not the "
                     "official BiomniBench score")
    save(fig, out, "figure3b_benchmarks", pd.DataFrame(rows), caption="Specialized biomedical analysis benchmarks. " +
         "; ".join(f"{'abc'[i]}, {p}" for i, p in enumerate(parts)) + ".")
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 4
def pick_model(df: pd.DataFrame, group: str, explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit if explicit in set(df.model) else None
    sub = df[df.group == group]
    return None if sub.empty else sub.groupby("model")["overall_score"].mean().sort_values(ascending=False).index[0]


def figure4(tables: Path, out: Path, local: Optional[str], frontier: Optional[str]) -> None:
    df = read(tables, "hypotheses.csv")
    if df.empty:
        print("  skip figure4: no hypotheses.csv"); return
    lm = pick_model(df, "local", local)
    fm = pick_model(df, "frontier", frontier) or pick_model(df, "open_hosted", frontier)
    if not lm or not fm:
        print("  skip figure4: need one local and one hosted model with hypotheses"); return
    labels = label_map(df)
    papers = [p for p in ("ido1", "neoantigen") if p in set(df.paper)] or sorted(set(df.paper))
    plt = mpl()
    fs, fsl = 6.2, 6.4
    xl, xa, xb = 0.02, 1.02, 4.07
    cw = 2.95
    nc = chars(cw - 0.05, fs)
    fields = [("Hypothesis", "statement"), ("Mechanism", "mechanism"), ("Evidence", "_evidence"),
              ("Confounder", "null_confounder"), ("Decisive test", "decisive_test"), ("Review scores", "_scores")]
    blocks, rows = [], []

    def best(frame, claim):
        f = frame[frame.source_claim_ids.fillna("").str.split(";").apply(lambda s: claim in s)] if claim else frame
        return f.sort_values(["rep", "overall_score"], ascending=[True, False]).iloc[0] if len(f) else None

    for paper in papers:
        sub = df[df.paper == paper]
        a, b = sub[sub.model == lm], sub[sub.model == fm]
        ca = {c for v in a.source_claim_ids.dropna() for c in str(v).split(";") if c}
        cb = {c for v in b.source_claim_ids.dropna() for c in str(v).split(";") if c}
        shared = ca & cb
        claim = max(shared, key=lambda c: float(best(a, c).overall_score or 0) + float(best(b, c).overall_score or 0)) if shared else None
        ha, hb = best(a, claim), best(b, claim)
        if ha is None or hb is None:
            continue
        cells = []
        for name, key in fields:
            vals = []
            for h in (ha, hb):
                if key == "_evidence":
                    vals.append(f"{int(h.evidence_support)} supporting, {int(h.evidence_contradict)} contradicting, "
                                f"{int(h.evidence_neutral)} neutral passages")
                elif key == "_scores":
                    exp = (f"; expert {h['expert_overall_priority']:.1f}/5" if "expert_overall_priority" in h.index
                           and pd.notna(h.get("expert_overall_priority")) else "")
                    vals.append(f"overall {h.overall_score:.2f} · support {h.support_score:.2f} · falsifiability "
                                f"{h.falsifiability_score:.2f} · feasibility {h.feasibility_score:.2f}{exp}")
                else:
                    vals.append(h[key])
            ta, tb = wrap(vals[0], nc, 6), wrap(vals[1], nc, 6)
            cells.append((name, ta, tb))
            rows.append({"paper": paper, "field": name, "claim_id": claim, "local_model": lm, "local": vals[0],
                         "hosted_model": fm, "hosted": vals[1]})
        src = wrap(ha.source_claim_summary if pd.notna(ha.source_claim_summary) else hb.source_claim_summary,
                   chars(W - xa - 0.05, fs), 3)
        blocks.append((paper, claim, src, cells))
    if not blocks:
        print("  skip figure4: no matched hypotheses"); return
    pad = 0.035
    H = 0.04
    for _, _, src, cells in blocks:
        H += lh(7.2) + 0.03 + lh(fsl) + 0.04 + nlines(src) * lh(fs) + 2 * pad + 0.04
        H += sum(max(nlines(a), nlines(b)) * lh(fs) + 2 * pad for _, a, b in cells) + 0.14
    fig, ax = canvas(plt, H)
    y = H - 0.04
    for bi, (paper, claim, src, cells) in enumerate(blocks):
        ax.text(xl, y, f"{'ab'[bi] if bi < 2 else chr(97 + bi)}  {PAPER_NAMES.get(paper, paper)}", fontsize=7.2,
                weight="bold", va="top")
        y -= lh(7.2) + 0.03
        ax.text(xa, y, labels.get(lm, lm), fontsize=fsl, weight="bold", color=GROUP_COLORS["local"], va="top")
        ax.text(xb, y, labels.get(fm, fm), fontsize=fsl, weight="bold",
                color=GROUP_COLORS["frontier" if fm in set(df[df.group == "frontier"].model) else "open_hosted"], va="top")
        y -= lh(fsl) + 0.04
        hgt = nlines(src) * lh(fs) + 2 * pad
        ax.add_patch(__import__("matplotlib").patches.Rectangle((xl, y - hgt), W - 0.04, hgt, fc="#f2f5f6", ec="none"))
        ax.text(xl + 0.03, y - pad, f"Source claim{f' {claim}' if claim else ''}", fontsize=fs, weight="bold", va="top")
        ax.text(xa, y - pad, src, fontsize=fs, va="top", linespacing=1.15, style="italic")
        y -= hgt
        for name, ta, tb in cells:
            hgt = max(nlines(ta), nlines(tb)) * lh(fs) + 2 * pad
            ax.text(xl + 0.03, y - pad, name, fontsize=fs, weight="bold", va="top")
            ax.text(xa, y - pad, ta, fontsize=fs, va="top", linespacing=1.15)
            ax.text(xb, y - pad, tb, fontsize=fs, va="top", linespacing=1.15)
            y -= hgt
            ax.plot([xl, W - 0.02], [y, y], color=RULE, lw=0.5)
        y -= 0.14
    save(fig, out, "figure4_matched_examples", pd.DataFrame(rows), caption=(
        f"Matched hypotheses from a local model ({labels.get(lm, lm)}) and a hosted model ({labels.get(fm, fm)}) "
        "built on the same source claim, for each paper: proposed mechanism, retrieved evidence, the confounder "
        "each must rule out, the decisive test, and review scores. When the models share no claim, each model's "
        "top-ranked card is shown."))
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 5 / 6
def reference_run(cv: pd.DataFrame, hyp: pd.DataFrame, paper: str, model: Optional[str]):
    sub = cv[cv.paper == paper]
    if sub.empty:
        return None, None
    if model and model in set(sub.model):
        return model, int(sub[sub.model == model].rep.min())
    hp = hyp[hyp.paper == paper] if not hyp.empty else hyp
    if not hp.empty:
        for m in hp.groupby("model")["overall_score"].mean().sort_values(ascending=False).index:
            if m in set(sub.model):
                return m, int(sub[sub.model == m].rep.min())
    m = sub.groupby("model").size().sort_values(ascending=False).index[0]
    return m, int(sub[sub.model == m].rep.min())


def figure5(tables: Path, out: Path, ref_model: Optional[str]) -> None:
    cv, hyp = read(tables, "claim_validation.csv"), read(tables, "hypotheses.csv")
    if cv.empty:
        print("  skip figure5: no claim_validation.csv (run validate_claims.py)"); return
    plt = mpl()
    from matplotlib.patches import Patch, Rectangle
    meta = json.loads((tables / "claim_validation_meta.json").read_text()) if (tables / "claim_validation_meta.json").is_file() else {}
    papers = [p for p in ("ido1", "neoantigen") if p in set(cv.paper)] or sorted(set(cv.paper))
    refs = {p: reference_run(cv, hyp, p, ref_model) for p in papers}
    subsets = {p: cv[(cv.paper == p) & (cv.model == refs[p][0]) & (cv.rep == refs[p][1])].reset_index(drop=True) for p in papers}
    heights = [0.14 * len(subsets[p]) + 0.85 for p in papers]
    show_c = not hyp.empty and "built_on_confirmed_claim" in hyp and hyp.built_on_confirmed_claim.notna().any()
    hc = 1.45 if show_c else 0
    fig = plt.figure(figsize=(W, sum(heights) + hc + 0.2), layout="constrained")
    n_sf = len(papers) + (1 if show_c else 0)
    raw_sfs = fig.subfigures(n_sf, 1, height_ratios=heights + ([hc] if show_c else []), hspace=0.03)
    sfs = [raw_sfs] if n_sf == 1 else list(raw_sfs)
    rows = []
    cols = [("KG\nentity", "n_kg_entities"), ("KG\nrelation", "n_kg_relations"), ("Harmoni-\nzome", "n_harmonizome"),
            ("Europe\nPMC", "literature_assessment"), ("Related\npapers", "n_related_papers")]
    lit_col = {"supports": STATUS_COLORS["confirmed"], "contradicts": STATUS_COLORS["contradicted"], "mixed": STATUS_COLORS["partial"]}
    for pi, paper in enumerate(papers):
        sf = sfs[pi]; sub = subsets[paper]; m, rep = refs[paper]
        gsx = sf.add_gridspec(1, 2, width_ratios=[4.6, 1.5], wspace=0.01)
        counts = sub.status.value_counts()
        summary = " · ".join(f"{int(counts.get(k, 0))} {STATUS_NAMES[k].lower()}" for k in STATUS_COLORS if counts.get(k, 0))
        # claim text
        axt = sf.add_subplot(gsx[0, 0]); axt.axis("off")
        axm = sf.add_subplot(gsx[0, 1], sharey=axt)
        nrow = max(len(sub), 1)
        axt.set_ylim(-0.6, nrow - 0.4); axt.set_xlim(0, 1)
        width = chars(4.6 / 6.1 * W * 0.93, 6)
        for r, row in sub.iterrows():
            yy = nrow - 1 - r
            axt.text(0.0, yy, f"{row.claim_id}", fontsize=6, weight="bold", va="center", color=STATUS_COLORS.get(row.status, INK))
            axt.text(0.045, yy, wrap(row.claim, width, 1), fontsize=6, va="center")
            for c, (_, key) in enumerate(cols):
                if key == "literature_assessment":
                    v = str(row[key]); colr = lit_col.get(v, "#eef0f2"); lab = {"supports": "S", "contradicts": "C", "mixed": "M"}.get(v, "")
                else:
                    v = int(row[key] or 0); colr = "#4a77a8" if v else "#eef0f2"; lab = str(v) if v else ""
                axm.add_patch(Rectangle((c - 0.44, yy - 0.42), 0.88, 0.84, color=colr, lw=0))
                if lab:
                    axm.text(c, yy, lab, ha="center", va="center", fontsize=5.6, color="white")
            rows.append({"paper": paper, "model": m, "rep": rep, **{k: row[k] for k in (
                "claim_id", "claim", "status", "entities", "kg_relations", "harmonizome", "literature_assessment", "literature_refs")}})
        axm.set_xlim(-0.5, len(cols) - 0.5)
        axm.set_xticks(range(len(cols)), [c[0].replace("\n", " ").replace("- ", "") for c in cols], fontsize=5.8,
                       rotation=40, ha="left", rotation_mode="anchor"); axm.xaxis.tick_top()
        axm.tick_params(length=0, labelleft=False); axm.spines[:].set_visible(False)
        sf.suptitle(f"{'ab'[pi]}  {PAPER_NAMES.get(paper, paper)}", x=0.0, ha="left", fontsize=7.2, weight="bold")
        sf.text(0.0, 1.0, f"\n\n{len(sub)} claims from {m} (run {rep}): {summary}", fontsize=6, color=MUTED,
                ha="left", va="top", transform=sf.transSubfigure)
    if show_c:
        sf = sfs[-1]
        ax = sf.add_subplot(1, 1, 1)
        order = order_models(hyp); labels, colors = label_map(hyp), color_map(hyp)
        x, ticks, names, cdata = 0, [], [], []
        for paper in papers:
            start = x
            for mm in order:
                vals = hyp[(hyp.paper == paper) & (hyp.model == mm)].built_on_confirmed_claim
                mean, lo, hi = boot_ci(vals)
                if not math.isnan(mean):
                    ax.bar(x, mean, color=colors[mm], width=0.72)
                    ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], color=INK, capsize=1.5, lw=0.6, capthick=0.6)
                    cdata.append({"paper": paper, "model": mm, "fraction": mean, "ci_low": lo, "ci_high": hi})
                ticks.append(x); names.append(labels[mm]); x += 1
            ax.text((start + x - 1) / 2, 1.04, PAPER_NAMES.get(paper, paper).split(" (")[0], ha="center", fontsize=6.2,
                    transform=ax.get_xaxis_transform())
            x += 0.8
        ax.set_xticks(ticks, names, rotation=35, ha="right", fontsize=6); ax.set_ylim(0, 1)
        ax.set_yticks([0, .5, 1]); ax.set_ylabel("Fraction of hypotheses", fontsize=6.5)
        ax.tick_params(axis="x", length=0)
        sf.suptitle("c  Hypotheses built on a confirmed source claim", x=0.0, ha="left", fontsize=7.2, weight="bold")
    fig.legend(handles=[Patch(color=c, label=STATUS_NAMES[k]) for k, c in STATUS_COLORS.items()] +
               [Patch(color="#4a77a8", label="database hit")], loc="outside lower center", ncol=5, fontsize=6)
    used = [n for n, k in (("OptimusKG", "optimuskg"), ("Harmonizome", "harmonizome")) if meta.get(k)] + ["Europe PMC"]
    save(fig, out, "figure5_validation", pd.DataFrame(rows), caption=(
        "Biological validation of paper claims against independent resources (" + ", ".join(used) + "). "
        "a, b, Each quoted source claim (ID coloured by status) and the evidence found for it (numbers = hits; "
        "S/C/M = Europe PMC supports / contradicts / mixed). A claim is confirmed when the knowledge graph links two of its "
        "entities or independent literature supports it; partial when its entities are present or literature is "
        "mixed. c, Fraction of each model's hypotheses that build on a confirmed claim (95% bootstrap CI). "
        "Database presence reflects prior knowledge and does not validate new hypotheses; absence is not evidence "
        "against a claim."))
    plt.close(fig)


def figure6(tables: Path, out: Path, ref_model: Optional[str], max_claims: int = 6) -> None:
    """Reasoning map: evidence -> source claims -> hypotheses -> confounder and decisive test."""
    cv, hyp = read(tables, "claim_validation.csv"), read(tables, "hypotheses.csv")
    if hyp.empty:
        print("  skip figure6: no hypotheses.csv"); return
    plt = mpl()
    papers = [p for p in ("ido1", "neoantigen") if p in set(hyp.paper)] or sorted(set(hyp.paper))
    fs, pad, vgap, gap = 6.0, 0.045, 0.07, 0.17
    cols = {"evidence": (0.02, 1.32), "claim": (1.51, 1.78), "hyp": (3.46, 1.78), "test": (5.41, 1.66)}
    allrows = []
    for pi, paper in enumerate(papers):
        if cv.empty:
            m = hyp[hyp.paper == paper].groupby("model").overall_score.mean().idxmax(); rep = 1
        else:
            m, rep = reference_run(cv, hyp, paper, ref_model)
        hs = hyp[(hyp.paper == paper) & (hyp.model == m) & (hyp.rep == rep)].sort_values("overall_score", ascending=False)
        claims = cv[(cv.paper == paper) & (cv.model == m) & (cv.rep == rep)] if not cv.empty else pd.DataFrame()
        cmap = {r.claim_id: r for r in claims.itertuples()} if not claims.empty else {}
        linked: Dict[str, List] = {}
        for h in hs.itertuples():
            for c in str(h.source_claim_ids or "").split(";"):
                if c and len(linked.get(c, [])) < 2:
                    linked.setdefault(c, []).append(h)
        cids = list(linked)[:max_claims]
        if not cids:
            print(f"  skip figure6 {paper}: no linked claims"); continue
        tw = {k: chars(w - 2 * pad, fs) for k, (_, w) in cols.items()}
        groups = []
        for c in cids:
            cr = cmap.get(c)
            status = getattr(cr, "status", "not_found") if cr is not None else "not_found"
            ctext = wrap(f"{c}  " + str(getattr(cr, "claim", "") if cr is not None else linked[c][0].source_claim_summary), tw["claim"], 7)
            ev = []
            if cr is not None:
                if cr.n_kg_relations:
                    ev.append("OptimusKG: " + str(cr.kg_relations).split(" | ")[0])
                elif cr.n_kg_entities:
                    ev.append(f"OptimusKG: {cr.kg_entities_found} present")
                if cr.n_harmonizome:
                    ev.append(f"Harmonizome: {cr.n_harmonizome} associations")
                if str(cr.literature_assessment) not in ("not assessed", "nan", ""):
                    ev.append(f"Europe PMC: {cr.literature_assessment} ({cr.n_literature} papers)")
            etext = "\n".join(wrap(e, tw["evidence"], 2) for e in ev) or "No database or literature match"
            hrows = []
            for h in linked[c]:
                ht = wrap(h.statement, tw["hyp"], 6) + f"\nScore {h.overall_score:.2f}"
                tt = "Rule out: " + wrap(h.null_confounder, tw["test"] - 4, 3) + "\nTest: " + wrap(h.decisive_test, tw["test"] - 4, 4)
                rh = max(nlines(ht), nlines(tt)) * lh(fs) + 2 * pad
                hrows.append((h, ht, tt, rh))
                allrows.append({"paper": paper, "model": m, "rep": rep, "claim_id": c, "claim_status": status,
                                "evidence": " / ".join(ev), "hypothesis": h.statement, "confounder": h.null_confounder,
                                "decisive_test": h.decisive_test, "score": h.overall_score})
            hsum = sum(r[3] for r in hrows) + vgap * (len(hrows) - 1)
            gh = max(nlines(ctext) * lh(fs) + 2 * pad, nlines(etext) * lh(fs) + 2 * pad, hsum)
            groups.append((c, status, ctext, etext, hrows, gh))
        head = lh(7) * 2 + 0.06
        H = 0.04 + head + sum(g[5] for g in groups) + gap * (len(groups) - 1) + 0.04
        fig, ax = canvas(plt, H)
        y = H - 0.04
        for key, title in (("evidence", "Independent evidence"), ("claim", "Source claim (quoted)"),
                           ("hyp", "Competing hypothesis"), ("test", "Confounder → decisive test")):
            ax.text(cols[key][0], y, title, fontsize=7, weight="bold", va="top")
        ax.text(cols["hyp"][0], y - lh(7), f"model: {labels_get(hs, m)}", fontsize=6, color=MUTED, va="top")
        y -= head
        for c, status, ctext, etext, hrows, gh in groups:
            sc = STATUS_COLORS[status]
            yc = y - gh / 2
            ch = nlines(ctext) * lh(fs) + 2 * pad; eh = nlines(etext) * lh(fs) + 2 * pad
            (xe, we), (xc, wc), (xh, wh), (xt, wt) = cols["evidence"], cols["claim"], cols["hyp"], cols["test"]
            rbox(ax, xe, yc + eh / 2, we, eh, sc, fc="white", lw=0.8)
            ax.text(xe + pad, yc + eh / 2 - pad, etext, fontsize=fs, va="top", linespacing=1.15)
            rbox(ax, xc, yc + ch / 2, wc, ch, sc, fc="#f3f8f4" if status == "confirmed" else "white", lw=1.0)
            ax.text(xc + pad, yc + ch / 2 - pad, ctext, fontsize=fs, va="top", linespacing=1.15)
            ax.annotate("", xy=(xc, yc), xytext=(xe + we, yc), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=sc,
                                                                            mutation_scale=6, shrinkA=0, shrinkB=0))
            yh = y
            for h, ht, tt, rh in hrows:
                ym = yh - rh / 2
                rbox(ax, xh, yh, wh, rh, GROUP_COLORS["local"], fc="#f3f7fb", lw=0.8)
                ax.text(xh + pad, yh - pad, ht, fontsize=fs, va="top", linespacing=1.15)
                rbox(ax, xt, yh, wt, rh, GROUP_COLORS["frontier"], fc="#fdf6ef", lw=0.8)
                ax.text(xt + pad, yh - pad, tt, fontsize=fs, va="top", linespacing=1.15)
                ax.annotate("", xy=(xh, ym), xytext=(xc + wc, yc), arrowprops=dict(
                    arrowstyle="-|>", lw=0.7, color=GROUP_COLORS["local"], mutation_scale=6, shrinkA=0, shrinkB=0,
                    connectionstyle="arc3,rad=0"))
                ax.annotate("", xy=(xt, ym), xytext=(xh + wh, ym), arrowprops=dict(
                    arrowstyle="-|>", lw=0.7, color=GROUP_COLORS["frontier"], mutation_scale=6, shrinkA=0, shrinkB=0))
                yh -= rh + vgap
            y -= gh + gap
        save(fig, out, f"figure6_reasoning_map_{paper}", caption=(
            f"Reasoning map for the {PAPER_NAMES.get(paper, paper)} paper ({labels_get(hs, m)}, run {rep}). Left to "
            "right: independent evidence for each quoted source claim (border colour = validation status, as in "
            "Fig. 5), the competing hypotheses built on it with their review score, and the confounder each must "
            "rule out with the decisive test that would separate them."))
        plt.close(fig)
    if allrows:
        pd.DataFrame(allrows).to_csv(out / "figure6_reasoning_map.csv", index=False)


def labels_get(df: pd.DataFrame, m: str) -> str:
    sub = df[df.model == m]
    return str(sub.label.iloc[0]) if "label" in df and len(sub) else m


# ----------------------------------------------------------------------------- supplementary
def figureS1(tables: Path, out: Path) -> None:
    runs, stages = read(tables, "runs.csv"), read(tables, "stages.csv")
    ok = runs[(runs.task == "hypotheses") & (runs.status == "ok")] if not runs.empty else runs
    if ok.empty:
        print("  skip figureS1: no successful hypothesis runs"); return
    plt = mpl()
    order = order_models(ok); labels = label_map(ok)
    n = len(order)
    fig = plt.figure(figsize=(W, max(1.8, 0.14 * n + 1.0)), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True, gridspec_kw={"width_ratios": [1.5, 1, 0.8]})
    ys = list(range(n))[::-1]
    st = stages[stages.task == "hypotheses"] if not stages.empty else pd.DataFrame()
    if not st.empty:
        per = st.groupby(["model", "stage", "paper", "rep"])["wall_seconds"].sum().groupby(["model", "stage"]).mean().unstack(fill_value=0)
        per = per.reindex(order).fillna(0)
        cmap = plt.get_cmap("tab20")
        left = [0.0] * n
        for k, c in enumerate(per.sum().sort_values(ascending=False).index):
            vals = (per[c] / 60).tolist()
            axes[0].barh(ys, vals, left=left, color=cmap(k % 20), label=c, height=0.7)
            left = [a + b for a, b in zip(left, vals)]
        axes[0].legend(loc="outside lower center" if False else "upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=5.6)
    axes[0].set_yticks(ys, [labels[m] for m in order]); axes[0].tick_params(axis="y", length=0)
    axes[0].set_xlabel("Minutes per paper run"); axes[0].set_title("a  Runtime by stage")
    agg = ok.groupby("model")[["prompt_tokens", "completion_tokens", "llm_calls", "gpu_hours"]].mean().reindex(order)
    axes[1].barh([y + 0.18 for y in ys], agg["prompt_tokens"] / 1e3, height=0.34, color="#6c8ebf", label="input")
    axes[1].barh([y - 0.18 for y in ys], agg["completion_tokens"] / 1e3, height=0.34, color="#d79b00", label="output")
    axes[1].set_xlabel("Thousand tokens per run"); axes[1].legend(loc="lower right"); axes[1].set_title("b  Tokens")
    axes[2].barh(ys, agg["gpu_hours"].fillna(0), color="#4a77a8", height=0.6)
    axes[2].set_xlabel("GPU-hours per run"); axes[2].set_title("c  GPU use")
    tab = runs.groupby(["model", "task"]).agg(runs=("status", "size"), ok=("status", lambda s: int((s == "ok").sum())),
                                             gpu_hours=("gpu_hours", "sum"), peak_gpu_mem_gib=("peak_gpu_mem_gib", "max"),
                                             retries=("retries", "sum"), failed_calls=("failed_calls", "sum")).reset_index()
    save(fig, out, "figureS1_compute", tab, caption=(
        "Compute profile of hypothesis-generation runs: a, wall-clock time by pipeline stage; b, input and output "
        "tokens; c, GPU-hours. Retries, failures and peak GPU memory for every task are in the accompanying .csv."))
    plt.close(fig)


def write_captions(out: Path) -> None:
    if not CAPTIONS:
        return
    lines = ["# Figure legends (drafts; numbers come from the plotted .csv files)", ""]
    for name, cap in CAPTIONS.items():
        lines += [f"**{name}.** {cap}", ""]
    (out / "figure_captions.md").write_text("\n".join(lines))
    print("  wrote figure_captions.md")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--registry", type=Path)
    ap.add_argument("--local-model"); ap.add_argument("--frontier-model")
    ap.add_argument("--reference-model", help="model whose claim ledger is shown in figures 5-6 (default: best-scoring)")
    ap.add_argument("--scifact-models", help="comma-separated keys for the confusion-matrix panels")
    ap.add_argument("--with-rationale", action="store_true")
    ap.add_argument("--only", help="comma-separated subset: 1,2,3,3b,4,5,6,S1 (default all but S1)")
    args = ap.parse_args()
    want = set((args.only or "1,2,3,3b,4,5,6").split(","))
    print(f"Figures -> {args.out}")
    if "1" in want: figure1(args.out, args.registry)
    if "2" in want: figure2(args.tables, args.out, args.scifact_models.split(",") if args.scifact_models else None,
                            args.with_rationale)
    if "3" in want: figure3(args.tables, args.out)
    if "3b" in want: figure3b(args.tables, args.out)
    if "4" in want: figure4(args.tables, args.out, args.local_model, args.frontier_model)
    if "5" in want: figure5(args.tables, args.out, args.reference_model)
    if "6" in want: figure6(args.tables, args.out, args.reference_model)
    if "S1" in want: figureS1(args.tables, args.out)
    write_captions(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
