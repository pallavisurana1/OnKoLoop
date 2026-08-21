#!/usr/bin/env python3
"""
Plot where a fine-tuned TSProm (DNABERT2) model puts attention across the
-2000/+1000 bp TSS window, for each transcript.

Consumes the output of tsprom_attention_regions.py.

Inputs (from --indir): token_attention.csv, attention_regions.csv
Outputs (to --indir/figures):
  1_attention_panels.pdf     MAIN FIGURE — one stacked panel per transcript,
                             shared axes, high-attention regions shaded,
                             top peaks labelled, consensus track at the bottom
  2_attention_heatmap.pdf    transcripts x position, one shared colour scale
  3_attention_profile_mean.pdf   TSProm-style 100 bp binned + smoothed mean
  4_region_density_TSS.pdf   where high-attention regions sit relative to TSS
  5_attention_genomic.pdf    same peaks on genomic coordinates (isoforms of one
                             gene overlaid — shows whether they share a promoter)
  region_summary.csv         per-transcript peak table

Usage:
  python tsprom_plot_attention.py --indir tsprom_attention_out
  python tsprom_plot_attention.py --indir attn_modelA --label "Model A / Global TSp"
  python tsprom_plot_attention.py --selftest      # synthetic data, no inputs needed
"""

import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.stats import gaussian_kde

UP, DOWN = 2000, 1000        # window; TSS at 0
BIN = 100                    # bp bin for the TSProm-style mean profile
SMOOTH = 25                  # bp rolling window for the per-transcript tracks
TOP_PEAKS = 3                # peaks labelled per panel

# single-hue sequential + reserved accents (no rainbow, no series cycling)
INK, MUTED = "#1a1a1a", "#6b6b6b"
LINE, FILL = "#1f5c8b", "#a8c8e0"
PEAK, TSS_C = "#c2410c", "#b91c1c"
CMAP = "Blues"

plt.rcParams.update({
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10,
})


# ── data prep ────────────────────────────────────────────────────────────────
def per_bp(tok):
    """Token rows -> one row per base pair, so a 12 bp token doesn't count
    the same as a 4 bp one when averaging over positions."""
    out = []
    for t in tok.itertuples():
        pos = np.arange(t.rel_start, t.rel_end + 1)
        out.append(pd.DataFrame({"transcript": t.transcript, "gene": t.gene,
                                 "pos": pos, "score": t.score, "mask": t.mask}))
    return pd.concat(out, ignore_index=True)


def profile(g):
    """Per-bp mean score reindexed onto the full window, plus smoothed copy."""
    p = g.groupby("pos")["score"].mean().reindex(np.arange(-UP, DOWN)).interpolate()
    return p, p.rolling(SMOOTH, center=True, min_periods=1).mean()


def label_of(tx, gene):
    return f"{gene} · {tx}" if gene and str(gene) != "nan" else tx


def merge_nearby(regions, gap):
    """Fuse high-attention regions separated by < gap bp. The extractor merges
    only strictly adjacent tokens, which leaves one dense peak split into dozens
    of slivers — unreadable as shading and misleading as a region count."""
    if gap <= 0:
        return regions
    out = []
    for tx, g in regions.groupby("transcript", sort=False):
        cur = None
        for r in g.sort_values("rel_start").itertuples():
            d = r._asdict()
            if cur and d["rel_start"] - cur["rel_end"] <= gap:
                cur["rel_end"] = max(cur["rel_end"], d["rel_end"])
                cur["max_score"] = max(cur["max_score"], d["max_score"])
                cur["_n"] += 1
                for k in ("genomic_start", "genomic_end"):
                    if k in d:
                        cur[k] = min(cur[k], d[k]) if k.endswith("start") else max(cur[k], d[k])
            else:
                if cur:
                    out.append(cur)
                cur = {k: v for k, v in d.items() if k != "Index"}
                cur["_n"] = 1
        if cur:
            out.append(cur)
    m = pd.DataFrame(out)
    m["width"] = m.rel_end - m.rel_start + 1
    print(f"[merge] {len(regions)} raw regions -> {len(m)} after merging gaps < {gap} bp")
    return m


def spaced_peaks(rt, n, min_sep=250):
    """Top-n peaks, greedily kept >= min_sep bp apart, so labels don't collide."""
    kept = []
    for r in rt.sort_values("max_score", ascending=False).itertuples():
        c = (r.rel_start + r.rel_end) / 2
        if all(abs(c - k) >= min_sep for k in kept):
            kept.append(c)
            yield r, c
        if len(kept) >= n:
            return


def save(fig, path):
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


# ── 1. main figure: small multiples, one panel per transcript ────────────────
def fig_panels(bp, regions, outdir, label):
    txs = list(dict.fromkeys(bp["transcript"]))
    n = len(txs)
    fig, axes = plt.subplots(n + 1, 1, figsize=(9, 1.15 * n + 2.0), sharex=True,
                             gridspec_kw={"height_ratios": [1] * n + [0.75], "hspace": 0.28})
    axes = np.atleast_1d(axes)

    smoothed = {tx: profile(bp[bp.transcript == tx])[1] for tx in txs}
    ymax = max(s.max() for s in smoothed.values()) * 1.35

    for ax, tx in zip(axes, txs):
        g = bp[bp.transcript == tx]
        raw, sm = profile(g)
        ax.fill_between(sm.index, 0, sm.values, color=FILL, alpha=0.75, lw=0, rasterized=True)
        ax.plot(raw.index, raw.values, color=LINE, lw=0.4, alpha=0.35, rasterized=True)
        ax.plot(sm.index, sm.values, color=LINE, lw=1.6)

        rt = regions[regions.transcript == tx]
        strong = set(rt.nlargest(max(len(rt) // 5, 8), "max_score").index)
        for r in rt.itertuples():                       # high-attention regions
            ax.axvspan(r.rel_start, r.rel_end, color=PEAK, lw=0,
                       alpha=0.22 if r.Index in strong else 0.07)

        # label only the strongest few peaks, spaced so the text can't collide
        for r, c in spaced_peaks(rt, TOP_PEAKS):
            ax.annotate(f"{int(c):+d}", xy=(c, sm.loc[int(np.clip(c, -UP, DOWN - 1))]),
                        xytext=(0, 7), textcoords="offset points", ha="center",
                        fontsize=7.5, color=PEAK, fontweight="bold")

        ax.axvline(0, color=TSS_C, ls="--", lw=1.2, zorder=0)
        ax.set_ylim(0, ymax)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#eeeeee", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.text(0.005, 0.94, label_of(tx, g["gene"].iloc[0]), transform=ax.transAxes,
                va="top", ha="left", fontsize=9, fontweight="bold", color=INK)
        ax.text(0.995, 0.94, f"{len(rt)} regions", transform=ax.transAxes,
                va="top", ha="right", fontsize=7.5, color=MUTED)

    # consensus track: how many transcripts are "high attention" at each position
    # (built from the same merged regions the panels shade, so the two agree)
    grid = np.arange(-UP, DOWN)
    counts = np.zeros(len(grid), int)
    for r in regions.itertuples():
        counts[np.clip(r.rel_start + UP, 0, len(grid) - 1):
               np.clip(r.rel_end + UP + 1, 0, len(grid))] += 1
    cons = pd.Series(counts, index=grid)
    ax = axes[-1]
    ax.fill_between(cons.index, 0, cons.values, color=PEAK, alpha=0.55, lw=0, step="mid")
    ax.axvline(0, color=TSS_C, ls="--", lw=1.2, zorder=0)
    ax.set_ylim(0, max(n, 1))
    ax.set_yticks([0, n])
    ax.set_ylabel("shared", fontsize=8, color=MUTED)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.text(0.005, 0.90, f"transcripts with high attention (of {n})",
            transform=ax.transAxes, va="top", fontsize=7.5, color=MUTED)

    ax.set_xlim(-UP, DOWN)
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.set_xlabel("Position relative to TSS (bp)", fontsize=11, color=INK)
    axes[n // 2].set_ylabel("Attention (normalised)", fontsize=11, color=INK)

    fig.suptitle(f"Where the model attends across the −2 kb/+1 kb promoter{label}",
                 fontsize=13, fontweight="bold", x=0.02, ha="left", y=0.995)
    fig.text(0.02, 0.0, "shaded = high-attention region (score > mean, > 2×min, token ≥ 4 bp);"
             " dashed red = TSS; labels = peak offset in bp",
             fontsize=7.5, color=MUTED, ha="left")
    save(fig, os.path.join(outdir, "1_attention_panels.pdf"))


# ── 2. heatmap ───────────────────────────────────────────────────────────────
def fig_heatmap(bp, outdir, label):
    b = bp.copy()
    b["bin"] = (b["pos"] // 50) * 50
    mat = b.pivot_table(index="transcript", columns="bin", values="score", aggfunc="mean")
    genes = b.groupby("transcript")["gene"].first()

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(mat) + 1.8))
    im = ax.imshow(mat.values, aspect="auto", cmap=CMAP, interpolation="nearest",
                   extent=[-UP, DOWN, len(mat), 0])
    ax.set_yticks(np.arange(len(mat)) + 0.5)
    ax.set_yticklabels([label_of(t, genes[t]) for t in mat.index], fontsize=8.5, color=INK)
    ax.axvline(0, color=TSS_C, ls="--", lw=1.4)
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.set_xlabel("Position relative to TSS (bp)", fontsize=11, color=INK)
    ax.set_title(f"Attention across transcripts{label}", fontsize=13,
                 fontweight="bold", loc="left", pad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label("Mean attention", fontsize=9)
    cb.outline.set_visible(False)
    save(fig, os.path.join(outdir, "2_attention_heatmap.pdf"))


# ── 3. TSProm-style binned mean profile ──────────────────────────────────────
def fig_mean_profile(bp, outdir, label):
    b = bp.copy()
    b["bin"] = (b["pos"] // BIN) * BIN
    avg, sem = b.groupby("bin")["score"].mean(), b.groupby("bin")["score"].sem()
    sm = avg.rolling(3, center=True).mean()

    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.fill_between(avg.index, avg - sem, avg + sem, color=FILL, alpha=0.5, lw=0,
                    label="± SEM across transcripts")
    ax.plot(avg.index, avg.values, color=MUTED, lw=0.9, alpha=0.6, label=f"Raw mean ({BIN} bp bins)")
    ax.plot(sm.index, sm.values, color=LINE, lw=2.2, label="Smoothed (3 bins)")
    ax.axvline(0, color=TSS_C, ls="--", lw=1.3, label="TSS")
    ax.set_xlim(-UP, DOWN)
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.grid(color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Position relative to TSS (bp)", fontsize=11)
    ax.set_ylabel("Mean attention", fontsize=11)
    ax.set_title(f"Mean attention profile{label}", fontsize=13, fontweight="bold", loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, os.path.join(outdir, "3_attention_profile_mean.pdf"))


# ── 4. where the high-attention regions sit ──────────────────────────────────
def fig_region_density(regions, outdir, label):
    centers = ((regions.rel_start + regions.rel_end) / 2).dropna().values
    if len(centers) < 3:
        print("[skip] too few regions for a density plot")
        return
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.hist(centers, bins=60, density=True, color=FILL, edgecolor="white",
            lw=0.4, rasterized=True, label="High-attention regions")
    x = np.linspace(-UP, DOWN, 1000)
    ax.plot(x, gaussian_kde(centers)(x), lw=2.2, color=LINE, label="Density (KDE)")
    ax.axvline(0, color=TSS_C, ls="--", lw=1.3, label="TSS")
    ax.set_xlim(-UP, DOWN)
    ax.xaxis.set_major_locator(MultipleLocator(500))
    ax.grid(color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Position relative to TSS (bp)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(f"Distribution of high-attention regions{label}", fontsize=13,
                 fontweight="bold", loc="left")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, os.path.join(outdir, "4_region_density_TSS.pdf"))


# ── 5. genomic coordinates: do the isoforms share peaks? ─────────────────────
def fig_genomic(regions, outdir, label):
    if not {"genomic_start", "genomic_end", "chrom"} <= set(regions.columns):
        return
    txs = list(dict.fromkeys(regions.transcript))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(txs) + 1.8))
    for i, tx in enumerate(txs):
        rt = regions[regions.transcript == tx]
        norm = rt.max_score / regions.max_score.max()
        for r, a in zip(rt.itertuples(), norm):
            ax.broken_barh([(r.genomic_start, max(r.genomic_end - r.genomic_start, 8))],
                           (i - 0.32, 0.64), facecolors=LINE, alpha=0.25 + 0.75 * a, lw=0)
        tss = rt.iloc[0]
        ax.plot([], [])
    ax.set_yticks(range(len(txs)))
    ax.set_yticklabels([label_of(t, regions[regions.transcript == t].gene.iloc[0]) for t in txs],
                       fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"Genomic position (chr{regions.chrom.iloc[0]})", fontsize=11)
    ax.set_title(f"High-attention regions on the genome{label}", fontsize=13,
                 fontweight="bold", loc="left")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save(fig, os.path.join(outdir, "5_attention_genomic.pdf"))


# ── driver ───────────────────────────────────────────────────────────────────
def run(indir, label, merge_gap=20):
    outdir = os.path.join(indir, "figures")
    os.makedirs(outdir, exist_ok=True)
    tok = pd.read_csv(os.path.join(indir, "token_attention.csv"))
    regions = merge_nearby(pd.read_csv(os.path.join(indir, "attention_regions.csv")), merge_gap)
    bp = per_bp(tok)
    print(f"[data] {tok.transcript.nunique()} transcripts, {len(tok)} tokens, "
          f"{len(regions)} high-attention regions")

    fig_panels(bp, regions, outdir, label)
    fig_heatmap(bp, outdir, label)
    fig_mean_profile(bp, outdir, label)
    fig_region_density(regions, outdir, label)
    fig_genomic(regions, outdir, label)

    r = regions.assign(center=((regions.rel_start + regions.rel_end) / 2).astype(int))
    summary = (r.sort_values("max_score", ascending=False)
                .groupby("transcript")
                .agg(gene=("gene", "first"), n_regions=("width", "size"),
                     total_bp=("width", "sum"), top_score=("max_score", "max"),
                     top_peak_rel_TSS=("center", "first"),
                     top_peak_seq=("seq", "first") if "seq" in r.columns else ("center", "first"))
                .reset_index())
    summary.to_csv(os.path.join(outdir, "region_summary.csv"), index=False)
    print("\n" + summary.drop(columns=[c for c in ["top_peak_seq"] if c in summary])
          .to_string(index=False))


def selftest():
    """Synthetic run: a planted peak at -50 bp must come back as the top peak,
    and every figure must be written. Fails loudly if binning/expansion breaks."""
    import tempfile
    rng = np.random.default_rng(0)
    tok, regs = [], []
    for k, tx in enumerate(["ENSMUSTTEST1", "ENSMUSTTEST2", "ENSMUSTTEST3"]):
        pos, rows = -UP, []
        while pos < DOWN:
            w = int(rng.integers(4, 12))
            s = 0.2 + rng.random() * 0.1 + (0.7 if -100 <= pos <= 0 else 0)
            rows.append(dict(transcript=tx, gene="CDH16", token="A" * w, score=s,
                             rel_start=pos, rel_end=pos + w - 1))
            pos += w
        m = np.mean([r["score"] for r in rows])
        for r in rows:
            r["mask"] = int(r["score"] > m)
        tok += rows
        regs += [dict(transcript=tx, gene="CDH16", chrom="8", strand=1,
                      rel_start=r["rel_start"], rel_end=r["rel_end"],
                      width=r["rel_end"] - r["rel_start"] + 1,
                      genomic_start=100_000 + k * 500 + r["rel_start"] + UP,
                      genomic_end=100_000 + k * 500 + r["rel_end"] + UP,
                      max_score=r["score"], mean_score=r["score"], seq="A" * 5)
                 for r in rows if r["mask"]]

    d = tempfile.mkdtemp()
    pd.DataFrame(tok).to_csv(os.path.join(d, "token_attention.csv"), index=False)
    pd.DataFrame(regs).to_csv(os.path.join(d, "attention_regions.csv"), index=False)
    run(d, " — selftest")

    bp = per_bp(pd.DataFrame(tok))
    assert abs(len(bp) - 3 * (UP + DOWN)) < 40, f"bp expansion lost bases: {len(bp)}"
    bp["bin"] = (bp["pos"] // BIN) * BIN
    peak = bp.groupby("bin")["score"].mean().idxmax()
    assert -100 <= peak <= 0, f"planted peak at -50 bp not recovered (got {peak})"
    for f in ["1_attention_panels.pdf", "2_attention_heatmap.pdf",
              "3_attention_profile_mean.pdf", "4_region_density_TSS.pdf",
              "5_attention_genomic.pdf", "region_summary.csv"]:
        assert os.path.exists(os.path.join(d, "figures", f)), f"missing {f}"
    print(f"\nselftest OK — peak bin {peak}; figures in {d}/figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default="tsprom_attention_out")
    ap.add_argument("--label", default="", help="figure-title suffix, e.g. 'Model A / Global TSp'")
    ap.add_argument("--merge-gap", type=int, default=20,
                    help="fuse high-attention regions closer than this (bp); 0 = off")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a.indir, f" — {a.label}" if a.label else "", a.merge_gap)
