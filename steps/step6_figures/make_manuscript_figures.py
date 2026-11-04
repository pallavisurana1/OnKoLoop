#!/usr/bin/env python3
"""Manuscript figures for the OnKoLoop 2026 paper. Every sub-figure is its own file (PNG+PDF+CSV)
so panels can be arranged freely in Illustrator/PowerPoint.

  fig1/  fig1_framework.json            editable framework spec (nodes/edges/text) - hand-edit, then convert
  fig2/  2a score by model (local vs frontier)   2b quality-dimension heatmap
         2c flawed vs comparator paired difference   2d pair concordance heatmap
  fig3/  3a-3c top-3 hypothesis cards (one reference run)  3d score profile
         3e/3f cross-model match similarity / matched score   fig3_hypothesis_discussion.md
  fig4/  4a-4c top-3 GWASMeta hypotheses from top models   4d human-validation summary
         human_validation_template.csv  (send to scientists; save results as human_validation_ratings.csv)
  fig5/  5a tokens 5b wall time 5c cost 5d validity 5e tokens per gate-passing hypothesis 5f score vs tokens
  fig2e/2f OnKoLoop vs plain-LLM baseline (score; flawed-vs-comparator separation)
  supp/  all hypotheses, per-model top hypotheses, per-model heatmap, SciFact accuracy, claims per paper

Inputs: <root>/step3_gwasmeta/status (GWASMeta local), <root>/step3_gwasmeta/argo/status (frontier,
optional), <root>/step2_retracted_pairs/status + manuscript/validation_pairs/pairs_key.tsv.
Nothing is invented: missing data -> the panel says so. Prices are only used if you provide them
(--pricing JSON {"<model_tag>": {"usd_per_1m_tokens": x}}, --gpu-usd-per-hour x).

  python make_manuscript_figures.py --root outputs/onkoloop2026/<id> --out-dir outputs/onkoloop2026/<id>/manuscript_figures
  python make_manuscript_figures.py --self-test
"""
from __future__ import annotations
import argparse, json, math, re, shutil, sys, tempfile, textwrap
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from runs import QUALITY, load_runs, read

LOCAL_C, FRONT_C, GREY, INK = "#116b71", "#d9822b", "#8a9aa0", "#15232c"
MODES = ("paper", "paper+data")
DIMS = {"overall_score": "Overall", "novelty_score": "Novelty", "feasibility_score": "Feasibility",
        "support_score": "Support", "falsifiability_score": "Falsifiability", "specificity_score": "Specificity"}

def plt_():
    import matplotlib; matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42,
                                "axes.spines.top": False, "axes.spines.right": False,
                                "axes.titleweight": "bold", "axes.titlesize": 11, "figure.facecolor": "white"})
    import matplotlib.pyplot as plt
    return plt

class Out:
    def __init__(self, base: Path): self.base = base
    def save(self, fig, sub: str, name: str, data: pd.DataFrame | None = None):
        d = self.base / sub; d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
        if data is not None: data.to_csv(d / f"{name}.csv", index=False)
        plt_().close(fig); print("wrote", d / f"{name}.png")

def empty_panel(out: Out, sub, name, title, msg):
    fig, ax = plt_().subplots(figsize=(4.5, 3)); ax.axis("off"); ax.set_title(title, loc="left")
    ax.text(.5, .5, msg, ha="center", va="center", wrap=True, color=GREY); out.save(fig, sub, name)

# ------------------------------------------------------------------ data
def label_of(r: dict) -> str:
    return str(r.get("model_label") or r.get("model_tag") or r.get("model_key"))

def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("hypotheses", "results")} for r in rows])
    if df.empty: return df
    df["model"] = [label_of(r) for r in rows]
    for c in ["wall_seconds", "reported_tokens", "llm_calls", "n_hypotheses", *QUALITY, "n_directional_verdicts"]:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["done"] = df["status"] == "complete"
    return df

def load_all(root: Path):
    local = load_runs(root / "step3_gwasmeta/status", root, "local")
    front = load_runs(root / "step3_gwasmeta/argo/status", root, "frontier") if (root / "step3_gwasmeta/argo/status").is_dir() else []
    pairs = load_runs(root / "step2_retracted_pairs/status", root, "local") if (root / "step2_retracted_pairs/status").is_dir() else []
    base = load_runs(root / "step4_plain_llm_baseline/status", root, "baseline") if (root / "step4_plain_llm_baseline/status").is_dir() else []
    return local, front, pairs, base

def order_models(df: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(df.sort_values(["source", "model"], ascending=[False, True])["model"]))  # local first

def color(source: str) -> str: return FRONT_C if source == "frontier" else LOCAL_C

# ------------------------------------------------------------------ fig 1
def fig1(out: Path):
    spec = {
      "_readme": "Edit freely, then convert (e.g. to SVG/PPTX). Coordinates are 0-100 on a 100x60 canvas; "
                 "nodes[].group selects the colour (input/generate/execute/interpret/output).",
      "title": "OnKoLoop", "subtitle": "Agentic hypothesis generation and evidence-grounded bioinformatics analysis",
      "canvas": {"width": 100, "height": 60},
      "palette": {"input": "#f7faf9", "generate": "#eaf3f2", "execute": "#f8fbfb", "interpret": "#f8fbfb",
                  "output": "#eef6f6", "accent": "#116b71", "ink": "#15232c", "frontier": "#d9822b"},
      "nodes": [
        {"id": "inputs", "label": "Inputs", "detail": "Paper | Paper + data | Data + question", "x": 3, "y": 44, "w": 14, "h": 10, "group": "input"},
        {"id": "generator", "label": "1  Generator", "detail": "Hybrid retrieval, claim ledger, specialised agents -> ranked alternative hypotheses", "x": 22, "y": 44, "w": 18, "h": 10, "group": "generate"},
        {"id": "requirements", "label": "2  Requirements", "detail": "Computable claim, data contract, controls, expected outputs, limits", "x": 45, "y": 44, "w": 18, "h": 10, "group": "generate"},
        {"id": "provider", "label": "3  Provider", "detail": "Local OptimusKG + Biomni lake first; public retrieval logged", "x": 68, "y": 44, "w": 19, "h": 10, "group": "generate"},
        {"id": "executor", "label": "4  Capability executor", "detail": "Validated adapter first (hybrid), agentic planner/coder otherwise", "x": 18, "y": 25, "w": 22, "h": 11, "group": "execute"},
        {"id": "interpret", "label": "5  Interpretation", "detail": "Identifier + pathway mapping; LLM summarises structured results only", "x": 45, "y": 25, "w": 22, "h": 11, "group": "interpret"},
        {"id": "literature", "label": "6  Literature context", "detail": "Europe PMC context; never changes statistics or verdict", "x": 72, "y": 25, "w": 17, "h": 11, "group": "interpret"},
        {"id": "report", "label": "Auditable report + follow-up plan", "detail": "Method, QC, tables, provenance, citations, caveats, tokens/timing; follow-ups need scientist confirmation", "x": 28, "y": 6, "w": 44, "h": 11, "group": "output"},
        {"id": "models_local", "label": "Local open-weight models (Ollama)", "detail": "Nemotron 4B/30B, Qwen2.5 32B, DeepSeek-R1 32B, Devstral 24B", "x": 3, "y": 6, "w": 21, "h": 8, "group": "input"},
        {"id": "models_front", "label": "Frontier models (Argo)", "detail": "Same pipeline, API backend", "x": 76, "y": 6, "w": 20, "h": 8, "group": "input"}],
      "edges": [["inputs", "generator"], ["generator", "requirements"], ["requirements", "provider"],
                ["provider", "executor"], ["executor", "interpret"], ["interpret", "literature"],
                ["interpret", "report"], ["literature", "report"], ["models_local", "generator"], ["models_front", "generator"]],
      "experiments": [
        {"id": "exp1", "label": "Experiment 1: 5 flawed vs 5 matched comparator papers (label never given to OnKoLoop), all models"},
        {"id": "exp2", "label": "Experiment 2: GWASMeta.pdf, paper and paper+data modes, local + frontier models"}],
      "guardrails": ["The executor receives data + method contract, not paper conclusions.",
                     "KG/lake and literature provide context, never p-values or verdict evidence.",
                     "Unknown analysis types stay generic until a skill contract is registered and tested."],
      "caption": "Figure 1. OnKoLoop framework. Solid arrows: standard execution path; local resources and cited literature are provenance-bearing context layers."}
    d = out / "fig1"; d.mkdir(parents=True, exist_ok=True)
    (d / "fig1_framework.json").write_text(json.dumps(spec, indent=2) + "\n"); print("wrote", d / "fig1_framework.json")

# ------------------------------------------------------------------ fig 2
def fig2(out: Out, gw: pd.DataFrame, pairs: pd.DataFrame, pair_rows):
    plt = plt_()
    if gw.empty:
        for n, t in (("2a", "Score by model"), ("2b", "Quality dimensions")):
            empty_panel(out, "fig2", f"fig{n}", t, "no completed GWASMeta runs"); 
    else:
        done = gw[gw.done]
        models = order_models(done) if not done.empty else []
        fig, ax = plt.subplots(figsize=(max(5, 1.0 * len(models) + 2), 4))
        w = .38; data = []
        for j, mode in enumerate(MODES):
            xs, ys = [], []
            for i, m in enumerate(models):
                s = done[(done.model == m) & (done["mode"] == mode)]["mean_overall_score"].dropna()
                if s.empty: continue
                src = done[done.model == m].source.iloc[0]
                ax.bar(i + (j - .5) * w, s.mean(), w, color=color(src), alpha=1 if j else .55, edgecolor="white")
                ax.errorbar(i + (j - .5) * w, s.mean(), yerr=s.std(ddof=1) if len(s) > 1 else 0, color=INK, capsize=2, lw=1)
                ax.scatter([i + (j - .5) * w] * len(s), s, s=10, color=INK, zorder=3)
                data.append(dict(model=m, mode=mode, mean=s.mean(), sd=s.std(ddof=1) if len(s) > 1 else np.nan, n=len(s)))
        ax.set_xticks(range(len(models)), models, rotation=35, ha="right"); ax.set_ylabel("Mean overall score (audit)")
        ax.set_ylim(0, 1); ax.set_title("a  Hypothesis score by model", loc="left")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=LOCAL_C, label="Local (Ollama)"), Patch(color=FRONT_C, label="Frontier (Argo)"),
                           Patch(color=GREY, alpha=.55, label="paper"), Patch(color=GREY, label="paper+data")], frameon=False, fontsize=8, ncol=2)
        out.save(fig, "fig2", "fig2a_score_by_model", pd.DataFrame(data))
        mode = "paper+data" if (done["mode"] == "paper+data").any() else "paper"
        heat = done[done["mode"] == mode].groupby("model")[list(QUALITY)].mean().reindex(models).dropna(how="all")
        fig, ax = plt.subplots(figsize=(7.5, .45 * max(len(heat), 3) + 2))
        if heat.empty: ax.axis("off")
        else:
            im = ax.imshow(heat.values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_yticks(range(len(heat)), heat.index); ax.set_xticks(range(len(QUALITY)), list(QUALITY.values()), rotation=40, ha="right", fontsize=8)
            for y in range(heat.shape[0]):
                for x in range(heat.shape[1]):
                    v = heat.iloc[y, x]
                    if pd.notna(v): ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < .45 else "black")
            fig.colorbar(im, ax=ax, fraction=.03)
        ax.set_title(f"b  Quality dimensions ({mode})", loc="left")
        out.save(fig, "fig2", "fig2b_quality_heatmap", heat.reset_index())
    # 2c / 2d — experiment 1
    if pairs.empty:
        for n, t in (("2c", "Flawed vs comparator"), ("2d", "Pair concordance")):
            empty_panel(out, "fig2", f"fig{n}", t, "experiment 1 not run / not collected")
        return
    pdone = pairs[pairs.done]
    mets = ["mean_overall_score", "mean_support", "mean_evidence_coverage", "source_claim_link_rate", "comparison_gate_pass_rate"]
    models = order_models(pdone) if not pdone.empty else []
    fig, ax = plt.subplots(figsize=(max(5, len(models) + 2), 4)); rows = []
    for i, m in enumerate(models):
        piv = pdone[pdone.model == m].groupby(["pair_id", "arm"])["mean_overall_score"].mean().unstack()
        if not {"flawed", "comparator"} <= set(piv.columns): continue
        d = (piv["comparator"] - piv["flawed"]).dropna()
        rng = np.random.default_rng(7); bs = [rng.choice(d, len(d)).mean() for _ in range(4000)] if len(d) > 1 else [np.nan] * 2
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        ax.errorbar(i, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], fmt="o", color=LOCAL_C, capsize=3, ms=7)
        ax.scatter([i + .0] * len(d), d, s=14, color=INK, alpha=.6, zorder=3)
        rows += [dict(model=m, pair_id=p, diff=v) for p, v in d.items()]
    ax.axhline(0, color=GREY, lw=1, ls="--"); ax.set_xticks(range(len(models)), models, rotation=35, ha="right")
    ax.set_ylabel("Overall score: comparator − flawed"); ax.set_title("c  Paired separation (95% bootstrap CI over pairs)", loc="left")
    out.save(fig, "fig2", "fig2c_flawed_vs_comparator", pd.DataFrame(rows))
    fig, ax = plt.subplots(figsize=(6.5, .45 * max(len(models), 3) + 2)); mat = np.full((len(models), len(mets)), np.nan); n_pairs = 0
    for i, m in enumerate(models):
        for j, c in enumerate(mets):
            piv = pdone[pdone.model == m].assign(v=pd.to_numeric(pdone[c], errors="coerce")).groupby(["pair_id", "arm"])["v"].mean().unstack()
            if {"flawed", "comparator"} <= set(piv.columns):
                d = (piv["comparator"] - piv["flawed"]).dropna(); n_pairs = max(n_pairs, len(d))
                if len(d): mat[i, j] = (d > 0).sum() / len(d)
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_yticks(range(len(models)), models); ax.set_xticks(range(len(mets)), [QUALITY[c] for c in mets], rotation=40, ha="right", fontsize=8)
    for (i, j), v in np.ndenumerate(mat):
        if not np.isnan(v): ax.text(j, i, f"{round(v * n_pairs)}/{n_pairs}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=.03, label="fraction of pairs: comparator higher")
    ax.set_title("d  Pair concordance", loc="left")
    out.save(fig, "fig2", "fig2d_pair_concordance", pd.DataFrame(mat, index=models, columns=mets).reset_index())

# ------------------------------------------------------------------ fig 2e/2f baseline
def pair_diff(df: pd.DataFrame, model: str, metric="mean_overall_score"):
    piv = df[(df.model == model) & df.done].groupby(["pair_id", "arm"])[metric].mean().unstack()
    if not {"flawed", "comparator"} <= set(piv.columns): return pd.Series(dtype=float)
    return (piv["comparator"] - piv["flawed"]).dropna()

def fig2_baseline(out: Out, gw: pd.DataFrame, base: pd.DataFrame, pairs: pd.DataFrame):
    plt = plt_()
    if base.empty or gw.empty:
        for n in ("2e", "2f"): empty_panel(out, "fig2", f"fig{n}", "OnKoLoop vs baseline", "step 4 baseline not run / not collected")
        return
    bg = base[(base.get("kind") == "gwasmeta") & base.done]; og = gw[(gw["mode"] == "paper") & gw.done & (gw.source == "local")]
    models = [m for m in order_models(og) if m in set(bg.model)] if not og.empty else []
    fig, ax = plt.subplots(figsize=(max(5, 1.0 * len(models) + 2), 4)); w = .38; rows = []
    for j, (name, d, c) in enumerate((("plain LLM", bg, GREY), ("OnKoLoop", og, LOCAL_C))):
        for i, m in enumerate(models):
            s = d[d.model == m]["mean_overall_score"].dropna()
            if s.empty: continue
            ax.bar(i + (j - .5) * w, s.mean(), w, color=c, label=name if i == 0 else None); ax.scatter([i + (j - .5) * w] * len(s), s, s=10, color=INK, zorder=3)
            rows.append(dict(model=m, system=name, mean=s.mean(), n=len(s)))
    ax.set_xticks(range(len(models)), models, rotation=35, ha="right"); ax.set_ylim(0, 1); ax.set_ylabel("Mean overall score (same critic)")
    ax.legend(frameon=False); ax.set_title("e  OnKoLoop vs plain-LLM baseline (GWASMeta, paper mode)", loc="left", fontsize=10)
    out.save(fig, "fig2", "fig2e_baseline_vs_onkoloop", pd.DataFrame(rows))
    bp = base[(base.get("kind") == "pair")]
    if bp.empty or pairs.empty:
        empty_panel(out, "fig2", "fig2f_baseline_pair_separation", "Baseline pair separation", "pairs not available"); return
    key = pairs[["pair_code", "arm"]].drop_duplicates() if "arm" in pairs else None
    bp = bp.drop(columns=["arm"], errors="ignore").merge(key, on="pair_code", how="left") if key is not None else bp
    fig, ax = plt.subplots(figsize=(max(5, 1.0 * len(models) + 2), 4)); rows = []
    for j, (name, d, c) in enumerate((("plain LLM", bp, GREY), ("OnKoLoop", pairs, LOCAL_C))):
        for i, m in enumerate(models):
            diff = pair_diff(d, m)
            if diff.empty: continue
            ax.errorbar(i + (j - .5) * .3, diff.mean(), yerr=diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0, fmt="o", color=c, capsize=3, label=name if i == 0 else None)
            rows.append(dict(model=m, system=name, mean_diff=diff.mean(), n_pairs=len(diff), n_comparator_higher=int((diff > 0).sum())))
    ax.axhline(0, color=GREY, ls="--", lw=1); ax.set_xticks(range(len(models)), models, rotation=35, ha="right")
    ax.set_ylabel("Overall: comparator − flawed (mean ± s.e.)"); ax.legend(frameon=False)
    ax.set_title("f  Flawed-paper separation: baseline vs OnKoLoop", loc="left", fontsize=10)
    out.save(fig, "fig2", "fig2f_baseline_pair_separation", pd.DataFrame(rows))

def supp_benchmarks(out: Out, root: Path):
    plt = plt_(); sf = root / "step5_public_benchmarks/scifact"
    rows = []
    for m in sorted(sf.glob("*/metrics.json")) if sf.is_dir() else []:
        d = read(m); lab = (m.parent / "model_label.txt")
        rows.append(dict(model=lab.read_text().strip() if lab.is_file() else m.parent.name, accuracy=d.get("accuracy"), macro_f1=d.get("macro_f1"),
                         majority=d.get("majority_class_accuracy"), n_pairs=d.get("n_pairs")))
    if rows:
        df = pd.DataFrame(rows); fig, ax = plt.subplots(figsize=(max(5, .9 * len(df) + 2), 3.8)); x = np.arange(len(df)); w = .38
        ax.bar(x - w / 2, df.accuracy, w, label="Accuracy", color=LOCAL_C); ax.bar(x + w / 2, df.macro_f1, w, label="Macro-F1", color=FRONT_C)
        ax.axhline(df.majority.mean(), color=GREY, ls="--", lw=1, label="Majority-class accuracy"); ax.set_ylim(0, 1)
        ax.set_xticks(x, df.model, rotation=35, ha="right"); ax.legend(frameon=False, fontsize=8)
        ax.set_title(f"S  Evidence labelling on SciFact (n={int(df.n_pairs.max())} claim-abstract pairs)", loc="left", fontsize=10)
        out.save(fig, "supp", "figS_scifact_evidence_labelling", df)
    ci = root / "step1_claims/claims_index.tsv"
    if ci.is_file():
        d = pd.read_csv(ci, sep="\t"); fig, ax = plt.subplots(figsize=(max(5, .5 * len(d) + 2), 3.4))
        cols = [FRONT_C if a == "flawed" else LOCAL_C for a in d.arm.fillna("")]
        ax.bar(range(len(d)), d.n_claims, color=cols); ax.set_xticks(range(len(d)), d.code, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("claims extracted"); ax.set_title("S  Step 1: claims per paper (orange = flawed)", loc="left", fontsize=10)
        out.save(fig, "supp", "figS_claims_per_paper", d)

# ------------------------------------------------------------------ hypotheses helpers
def hyp_rows(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for r in rows:
        if r.get("status") != "complete": continue
        for h in r["hypotheses"]:
            res = next((x for x in r["results"] if x.get("hypothesis_id") in (h.get("id"),) or x.get("id") == h.get("id")), {})
            ev = h.get("evidence") or []
            recs.append(dict(model=label_of(r), source=r["source"], mode=r.get("mode"), repeat=r.get("repeat"),
                             id=h.get("id"), statement=h.get("statement", ""), mechanism=h.get("mechanism", ""),
                             decisive_test=h.get("decisive_test", ""), null_confounder=h.get("null_confounder", ""),
                             alternative=h.get("alternative", ""), n_support=sum(e.get("label") == "SUPPORT" for e in ev),
                             n_contradict=sum(e.get("label") == "CONTRADICT" for e in ev), n_evidence=len(ev),
                             verdict=res.get("status", "not_run"),
                             **{k: float(h.get(k) or 0) for k in DIMS}))
    return pd.DataFrame(recs)

def toks(t: str) -> Counter: return Counter(re.findall(r"[a-z0-9]{3,}", t.lower()))
def cos(a: Counter, b: Counter) -> float:
    n = sum(a[k] * b[k] for k in a); d = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return n / d if d else 0.0

def card(out: Out, sub, name, tag, h: pd.Series, header: str):
    plt = plt_(); fig, ax = plt.subplots(figsize=(5.2, 5.6)); ax.axis("off")
    ax.set_title(f"{tag}  {header}", loc="left", fontsize=11)
    parts = [("Hypothesis", h.statement), ("Mechanism", h.mechanism), ("Alternative / null", h.alternative or h.null_confounder),
             ("Decisive test", h.decisive_test)]
    y = 1.0
    for k, v in parts:
        if not str(v).strip(): continue
        ax.text(0, y, k, fontsize=9, weight="bold", color=LOCAL_C, va="top", transform=ax.transAxes); y -= .04
        wrapped = textwrap.fill(str(v), 62, max_lines=6, placeholder=" …")
        ax.text(0, y, wrapped, fontsize=8.2, va="top", color=INK, transform=ax.transAxes)
        y -= .035 * (wrapped.count("\n") + 1) + .045
    ax.text(0, 0.0, f"{h.model} | {h['mode']} | overall {h.overall_score:.2f} | evidence +{int(h.n_support)}/−{int(h.n_contradict)} | verdict: {h.verdict}",
            fontsize=7.5, color=GREY, transform=ax.transAxes)
    out.save(fig, sub, name, pd.DataFrame([h]))

# ------------------------------------------------------------------ fig 3
def fig3(out: Out, local, front, a):
    plt = plt_()
    allrows = [r for r in (front + local) if r.get("mode") == "paper" and r.get("status") == "complete" and r["hypotheses"]]
    if not allrows:
        for n in "abcdef": empty_panel(out, "fig3", f"fig3{n}", "Fig 3", "no completed paper-mode runs"); 
        return
    H = hyp_rows(allrows)
    ref_model = a.fig3_model or (H[H.source == "frontier"] if (H.source == "frontier").any() else H).groupby("model").overall_score.mean().idxmax()
    ref = H[H.model == ref_model]; ref = ref[ref.repeat == ref.repeat.min()].sort_values("overall_score", ascending=False)
    top = ref.head(3).reset_index(drop=True)
    for i, (_, h) in enumerate(top.iterrows()):
        card(out, "fig3", f"fig3{'abc'[i]}_hypothesis_{i+1}", "abc"[i], h, f"Top hypothesis {i+1}")
    fig, ax = plt.subplots(figsize=(6, 3.8)); w = .26
    for i, (_, h) in enumerate(top.iterrows()):
        ax.bar(np.arange(len(DIMS)) + (i - 1) * w, [h[k] for k in DIMS], w, label=f"H{i+1}")
    ax.set_xticks(range(len(DIMS)), list(DIMS.values()), rotation=30, ha="right"); ax.set_ylim(0, 1); ax.legend(frameon=False)
    ax.set_title(f"d  Score profile ({ref_model})", loc="left"); out.save(fig, "fig3", "fig3d_score_profile", top[["statement", *DIMS]])
    others = [m for m in order_models(H) if m != ref_model]
    sim = np.full((len(top), len(others)), np.nan); sc = sim.copy(); match = {}
    for j, m in enumerate(others):
        cand = H[H.model == m]
        for i, (_, h) in enumerate(top.iterrows()):
            if cand.empty: continue
            s = [cos(toks(h.statement + " " + h.mechanism), toks(c.statement + " " + c.mechanism)) for _, c in cand.iterrows()]
            k = int(np.argmax(s)); sim[i, j] = s[k]; sc[i, j] = cand.iloc[k].overall_score; match[(i, m)] = cand.iloc[k]
    for name, mat, title, cmap, lab in (("fig3e_cross_model_similarity", sim, "e  Closest matching hypothesis (cosine)", "Blues", "similarity"),
                                       ("fig3f_matched_score", sc, "f  Overall score of matched hypothesis", "viridis", "overall score")):
        fig, ax = plt.subplots(figsize=(max(4, .9 * len(others) + 2), 3))
        im = ax.imshow(mat, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(others)), others, rotation=35, ha="right"); ax.set_yticks(range(len(top)), [f"H{i+1}" for i in range(len(top))])
        for (i, j), v in np.ndenumerate(mat):
            if not np.isnan(v): ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v < .5 else "black")
        fig.colorbar(im, ax=ax, fraction=.04, label=lab); ax.set_title(title, loc="left")
        out.save(fig, "fig3", name, pd.DataFrame(mat, columns=others).assign(hypothesis=[f"H{i+1}" for i in range(len(top))]))
    md = [f"# Figure 3 discussion material\n\nReference run: **{ref_model}** (paper mode). Matching is lexical (cosine on statement+mechanism); read the matches, do not trust the number.\n"]
    for i, (_, h) in enumerate(top.iterrows()):
        md.append(f"\n## H{i+1} — {h.statement}\n\n*Mechanism:* {h.mechanism}\n\n*Decisive test:* {h.decisive_test}\n")
        for m in others:
            if (i, m) in match:
                c = match[(i, m)]; md.append(f"- **{m}** (sim {sim[i, others.index(m)]:.2f}, overall {c.overall_score:.2f}): {c.statement}")
    (out.base / "fig3").mkdir(parents=True, exist_ok=True)
    (out.base / "fig3/fig3_hypothesis_discussion.md").write_text("\n".join(md) + "\n")

# ------------------------------------------------------------------ fig 4 + supp
def fig4(out: Out, local, front, a):
    plt = plt_(); mode = "paper+data"
    rows = [r for r in (local + front) if r.get("mode") == mode and r.get("status") == "complete"]
    if not rows: rows = [r for r in (local + front) if r.get("status") == "complete"]; mode = "paper"
    H = hyp_rows(rows)
    if H.empty:
        for n in "abcd": empty_panel(out, "fig4", f"fig4{n}", "Fig 4", "no completed GWASMeta runs"); 
        return
    best = H.groupby("model").overall_score.mean().sort_values(ascending=False).head(a.fig4_top_models).index.tolist()
    pool = H[H.model.isin(best)].sort_values("overall_score", ascending=False)
    picked = []
    for _, h in pool.iterrows():
        if all(cos(toks(h.statement), toks(p.statement)) < .6 for p in picked): picked.append(h)
        if len(picked) == 3: break
    for _, h in pool.iterrows():          # fewer than 3 distinct -> fill with next best
        if len(picked) >= 3: break
        if not any(h.id == p.id for p in picked): picked.append(h)
    top = pd.DataFrame(picked).reset_index(drop=True); top["key"] = [f"H4.{i+1}" for i in range(len(top))]
    for i, (_, h) in enumerate(top.iterrows()):
        card(out, "fig4", f"fig4{'abc'[i]}_gwasmeta_hypothesis_{i+1}", "abc"[i], h, f"GWASMeta {h.key} ({h.model})")
    d = out.base / "fig4"; d.mkdir(parents=True, exist_ok=True)
    tmpl = pd.DataFrame([dict(hypothesis_key=h.key, model=h.model, statement=h.statement, rater="", plausibility_1to5="",
                              novelty_1to5="", testability_1to5="", would_pursue_0or1="", comments="") for _, h in top.iterrows()])
    tmpl.to_csv(d / "human_validation_template.csv", index=False)
    rated = Path(a.human_ratings) if a.human_ratings else d / "human_validation_ratings.csv"
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    if rated.is_file():
        R = pd.read_csv(rated); crit = ["plausibility_1to5", "novelty_1to5", "testability_1to5"]
        for j, c in enumerate(crit):
            for i, k in enumerate(top.key):
                v = pd.to_numeric(R[R.hypothesis_key == k][c], errors="coerce").dropna()
                if len(v): ax.errorbar(j + (i - 1) * .22, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", capsize=3, label=k if j == 0 else None)
        ax.set_xticks(range(3), ["Plausibility", "Novelty", "Testability"]); ax.set_ylim(.5, 5.5); ax.set_ylabel("Scientist rating (1-5)")
        ax.legend(frameon=False); ax.set_title(f"d  Human validation (n raters = {R.rater.nunique()})", loc="left")
    else:
        ax.axis("off"); ax.set_title("d  Human validation", loc="left")
        ax.text(.5, .5, "pending: fill human_validation_template.csv\nand save as human_validation_ratings.csv", ha="center", va="center", color=GREY)
    out.save(fig, "fig4", "fig4d_human_validation", None)
    s = out.base / "supp"; s.mkdir(parents=True, exist_ok=True)
    H.sort_values("overall_score", ascending=False).to_csv(s / "supp_all_gwasmeta_hypotheses.csv", index=False)
    H.sort_values("overall_score", ascending=False).groupby("model").head(5).to_csv(s / "supp_top5_per_model.csv", index=False)
    piv = H.groupby(["model", "verdict"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.5)); piv.plot.barh(stacked=True, ax=ax, colormap="tab20"); ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1, 1))
    ax.set_title("S  Verdict outcomes per model", loc="left"); ax.set_ylabel(""); out.save(fig, "supp", "figS_verdicts_per_model", piv.reset_index())

# ------------------------------------------------------------------ fig 5
def fig5(out: Out, gw: pd.DataFrame, a):
    plt = plt_()
    if gw.empty:
        for n in "abcdef": empty_panel(out, "fig5", f"fig5{n}", "Fig 5", "no runs")
        return
    pricing = read(Path(a.pricing)) if a.pricing else {}
    g = gw.copy()
    g["tokens"] = g.reported_tokens; g["hours"] = g.wall_seconds / 3600
    def usd(r):
        p = (pricing.get(r.get("model_tag")) or pricing.get(r.model) or {}).get("usd_per_1m_tokens")
        if r.source == "frontier": return r.tokens / 1e6 * p if p is not None and pd.notna(r.tokens) else np.nan
        return r.hours * a.gpu_usd_per_hour if a.gpu_usd_per_hour is not None and pd.notna(r.hours) else np.nan
    g["usd"] = g.apply(usd, axis=1)
    g["gate_pass_hyps"] = g.n_hypotheses * g.comparison_gate_pass_rate
    g["tokens_per_valid_hyp"] = g.tokens / g.gate_pass_hyps.replace(0, np.nan)
    done = g[g.done]; models = order_models(done) if not done.empty else order_models(g)
    def barpanel(col, name, title, ylabel, log=False):
        fig, ax = plt.subplots(figsize=(max(5, .9 * len(models) + 2), 3.8)); rows = []
        for i, m in enumerate(models):
            s = done[done.model == m][col].dropna()
            if s.empty: continue
            src = done[done.model == m].source.iloc[0]
            ax.bar(i, s.mean(), color=color(src)); ax.scatter([i] * len(s), s, s=10, color=INK, zorder=3)
            if len(s) > 1: ax.errorbar(i, s.mean(), yerr=s.std(ddof=1), color=INK, capsize=2)
            rows.append(dict(model=m, mean=s.mean(), n=len(s)))
        if log and rows: ax.set_yscale("log")
        if not rows: ax.text(.5, .5, "no data (provide --pricing / --gpu-usd-per-hour)" if col == "usd" else "no data", transform=ax.transAxes, ha="center", color=GREY)
        ax.set_xticks(range(len(models)), models, rotation=35, ha="right"); ax.set_ylabel(ylabel); ax.set_title(title, loc="left")
        out.save(fig, "fig5", name, pd.DataFrame(rows))
    barpanel("tokens", "fig5a_tokens", "a  Reported tokens per run (generator)", "tokens", log=True)
    done = done.assign(minutes=done.wall_seconds / 60); barpanel("minutes", "fig5b_wall_time", "b  Wall time per run (generator)", "minutes")
    barpanel("usd", "fig5c_cost", "c  Cost per run (USD; only if prices supplied)", "USD")
    fig, ax = plt.subplots(figsize=(max(5, .9 * len(models) + 2), 3.8)); w = .27; rows = []
    comp = g.groupby("model").done.mean()
    for j, (col, lab) in enumerate((("done", "Completion rate"), ("source_claim_link_rate", "Claim linkage"), ("comparison_gate_pass_rate", "Comparison gate"))):
        vals = [comp.get(m, np.nan) if col == "done" else done[done.model == m][col].mean() for m in models]
        ax.bar(np.arange(len(models)) + (j - 1) * w, vals, w, label=lab); rows += [dict(model=m, metric=lab, value=v) for m, v in zip(models, vals)]
    ax.set_xticks(range(len(models)), models, rotation=35, ha="right"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=8)
    ax.set_title("d  Validity / reliability of results", loc="left"); out.save(fig, "fig5", "fig5d_validity", pd.DataFrame(rows))
    barpanel("tokens_per_valid_hyp", "fig5e_tokens_per_valid_hypothesis", "e  Tokens per gate-passing hypothesis", "tokens", log=True)
    fig, ax = plt.subplots(figsize=(5, 4)); s = done.groupby(["model", "source"], as_index=False)[["tokens", "mean_overall_score", "hours"]].mean()
    for _, r in s.iterrows():
        if pd.notna(r.tokens) and pd.notna(r.mean_overall_score):
            ax.scatter(r.tokens, r.mean_overall_score, s=40 + 300 * (r.hours if pd.notna(r.hours) else 0) / max(s.hours.max(), 1e-9) if s.hours.notna().any() else 60, color=color(r.source), alpha=.8)
            ax.annotate(r.model, (r.tokens, r.mean_overall_score), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("tokens per run"); ax.set_ylabel("mean overall score"); ax.set_title("f  Score vs token cost (size = wall time)", loc="left")
    out.save(fig, "fig5", "fig5f_score_vs_tokens", s)
    g.drop(columns=["status"], errors="ignore").to_csv(out.base / "fig5" / "fig5_economics_all_runs.csv", index=False)

# ------------------------------------------------------------------ main
def run(root: Path, out_dir: Path, a) -> int:
    out = Out(out_dir); fig1(out_dir)
    local, front, pairs_rows, base_rows = load_all(root)
    gw = to_frame(local + front); pairs = to_frame(pairs_rows)
    key = (Path(a.pairs_dir) if getattr(a, "pairs_dir", None) else Path(__file__).resolve().parents[2] / "manuscript/validation_pairs") / "pairs_key.tsv"
    if not pairs.empty and key.is_file():
        pairs = pairs.drop(columns=["arm"], errors="ignore").merge(pd.read_csv(key, sep="\t")[["code", "arm"]], left_on="pair_code", right_on="code", how="left")
        pairs["pair_id"] = pairs["pair_id"].astype(str)
    elif not pairs.empty: pairs = pairs.iloc[0:0]
    fig2(out, gw, pairs, pairs_rows); fig2_baseline(out, gw, to_frame(base_rows), pairs); fig3(out, local, front, a); fig4(out, local, front, a); fig5(out, gw, a)
    supp_benchmarks(out, root)
    return 0

def self_test() -> int:
    import random; rnd = random.Random(3)
    tmp = Path(tempfile.mkdtemp(prefix="onko_fig_")); root = tmp / "bench"
    def mk(status_dir: Path, name: str, rec: dict, n_h=4, score=.5):
        run = root / "cells" / name / f"run_{name}"; (run / "generator").mkdir(parents=True)
        hyps = [dict(id=f"{name}-{i}", statement=f"Variant at locus {i} alters risk via gene {rnd.choice('ABCD')} signalling in {name}",
                     mechanism="enhancer disruption", decisive_test="colocalisation with eQTL", null_confounder="ancestry stratification",
                     evidence=[dict(label=rnd.choice(["SUPPORT", "CONTRADICT", "NEUTRAL"]))] * 3,
                     **{k: min(1, max(0, score + rnd.uniform(-.2, .2))) for k in DIMS}) for i in range(n_h)]
        (run / "generator/hypotheses.json").write_text(json.dumps(dict(hypotheses=hyps, metrics={
            "n_hypotheses": n_h, "mean_overall_score": score, "mean_support": score, "source_claim_link_rate": .8,
            "comparison_gate_pass_rate": .7, "mean_evidence_coverage": .6},
            run_meta=dict(execution_metrics=dict(wall_seconds=rnd.uniform(300, 3000), total_reported_tokens=rnd.randint(20000, 200000), llm_calls=40)))))
        (run / "results.json").write_text(json.dumps([dict(hypothesis_id=h["id"], status="uncertain") for h in hyps]))
        status_dir.mkdir(parents=True, exist_ok=True)
        (status_dir / f"{name}.json").write_text(json.dumps(dict(rec, run_dir=str(run), run_stamp=f"run_{name}", status="complete")))
    local = ["Nemotron 4B", "Nemotron 30B", "Qwen 32B", "DeepSeek 32B", "Devstral 24B"]
    for m in local:
        for mode in MODES:
            for r in (1, 2):
                mk(root / "step3_gwasmeta/status", f"{mode.replace('+', '_')}_{m.replace(' ', '')}_r{r}", dict(mode=mode, model_label=m, model_tag=m, repeat=r), score=rnd.uniform(.4, .7))
    for m in ("GPT-5", "Claude Opus"):
        for mode in MODES: mk(root / "step3_gwasmeta/argo/status", f"argo_{mode.replace('+', '_')}_{m.replace(' ', '')}", dict(mode=mode, model_label=m, model_tag=f"argo:{m}", repeat=1), score=.7)
    for m in local:
        for r in (1, 2): mk(root / "step4_plain_llm_baseline/status", f"gwas_base_{m.replace(' ', '')}_r{r}", dict(mode="paper", model_label=m, model_tag=m, repeat=r, kind="gwasmeta"), score=rnd.uniform(.3, .55))
    for m in local:
        sd = root / "step5_public_benchmarks/scifact" / m.replace(" ", ""); sd.mkdir(parents=True)
        (sd / "metrics.json").write_text(json.dumps(dict(accuracy=rnd.uniform(.4, .7), macro_f1=rnd.uniform(.3, .6), majority_class_accuracy=.45, n_pairs=300))); (sd / "model_label.txt").write_text(m)
    (root / "step1_claims").mkdir(); (root / "step1_claims/claims_index.tsv").write_text("code\tpair_id\tarm\tn_claims\nP01A\tpair1\tflawed\t9\nP01B\tpair1\tcomparator\t11\nGWASMeta\t\t\t14\n")
    key = ["code\tpair_id\tarm\tsource_pdf\tsha256"]
    for p in range(1, 6):
        for L, arm in zip("AB", ("flawed", "comparator")):
            code = f"P0{p}{L}"; key.append(f"{code}\tpair{p}\t{arm}\tx\ty")
            for m in local: mk(root / "step4_plain_llm_baseline/status", f"base_{code}_{m.replace(' ', '')}", dict(mode="paper", model_label=m, model_tag=m, repeat=1, kind="pair", pair_code=code, pair_id=f"pair{p}"), score=.5)
            for m in local: mk(root / "step2_retracted_pairs/status", f"{code}_{m.replace(' ', '')}", dict(mode="paper", model_label=m, model_tag=m, repeat=1, pair_code=code, pair_id=f"pair{p}", arm=arm), score=.45 if arm == "flawed" else .6)
    (root / "pk").mkdir(); (root / "pk/pairs_key.tsv").write_text("\n".join(key) + "\n")
    ns = argparse.Namespace(fig3_model=None, fig4_top_models=3, human_ratings=None, pricing=None, gpu_usd_per_hour=None, pairs_dir=root / "pk")
    run(root, tmp / "figs", ns)
    need = ["fig2/fig2e_baseline_vs_onkoloop.png", "fig2/fig2f_baseline_pair_separation.png", "supp/figS_scifact_evidence_labelling.png", "supp/figS_claims_per_paper.png", "fig1/fig1_framework.json", "fig2/fig2a_score_by_model.png", "fig2/fig2c_flawed_vs_comparator.png", "fig2/fig2d_pair_concordance.png",
            "fig3/fig3a_hypothesis_1.png", "fig3/fig3e_cross_model_similarity.png", "fig3/fig3_hypothesis_discussion.md",
            "fig4/fig4c_gwasmeta_hypothesis_3.png", "fig4/human_validation_template.csv", "fig5/fig5a_tokens.png", "fig5/fig5f_score_vs_tokens.png",
            "supp/supp_all_gwasmeta_hypotheses.csv"]
    miss = [n for n in need if not (tmp / "figs" / n).is_file()]
    import subprocess; r = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "step2_retracted_pairs/compare.py"), "--root", str(root), "--out-dir", str(tmp / "cmp"), "--pairs-dir", str(root / "pk")], capture_output=True, text=True)
    if r.returncode or not (tmp / "cmp/pairs_summary.md").is_file(): miss.append("pairs_summary.md: " + r.stderr[-300:])
    print("SELF-TEST", "FAIL missing: " + str(miss) if miss else f"PASS ({len(list((tmp/'figs').rglob('*.png')))} png) in {tmp/'figs'}")
    return 1 if miss else 0

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path); ap.add_argument("--out-dir", type=Path); ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--fig3-model", help="model label to use as the Fig 3 reference run (default: best frontier model)")
    ap.add_argument("--pairs-dir", type=Path, help="dir with pairs_key.tsv (default manuscript/validation_pairs)")
    ap.add_argument("--fig4-top-models", type=int, default=3)
    ap.add_argument("--human-ratings", help="CSV of scientist ratings (see fig4/human_validation_template.csv)")
    ap.add_argument("--pricing", help='JSON {"<model_tag>": {"usd_per_1m_tokens": x}} - never guessed')
    ap.add_argument("--gpu-usd-per-hour", type=float, default=None)
    a = ap.parse_args()
    if a.self_test: return self_test()
    if not a.root or not a.out_dir: ap.error("--root and --out-dir required")
    return run(a.root, a.out_dir, a)
if __name__ == "__main__": raise SystemExit(main())
