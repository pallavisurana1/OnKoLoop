#!/usr/bin/env python3
"""STEP 4 summary — OnKoLoop vs the plain-LLM baseline, same models, same scoring.

  baseline_vs_onkoloop.csv   per model: mean of each shared metric for OnKoLoop (step 3, hybrid, paper mode) and baseline
  baseline_pairs_separation.csv   flawed-vs-comparator separation (overall score) for baseline vs OnKoLoop (step 2)
  baseline_summary.md        readable version
Only metrics that exist for both are compared (claim linkage / comparison gate need the claim ledger the baseline lacks).
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from runs import QUALITY, load_runs

SHARED = ["mean_overall_score", "mean_novelty", "mean_feasibility", "mean_support", "mean_falsifiability",
          "mean_specificity", "mean_evidence_coverage", "mean_computable_testability"]

def frame(rows, name):
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("hypotheses", "results")} for r in rows])
    if df.empty: return df
    df["system"] = name; df["model"] = [r.get("model_label") or r.get("model_tag") for r in rows]
    for c in SHARED: df[c] = pd.to_numeric(df.get(c), errors="coerce")
    return df[df.status == "complete"]

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--root", type=Path, required=True); ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
    b4 = a.root / "step4_plain_llm_baseline/status"
    if not b4.is_dir(): print("no baseline runs"); return 1
    base = frame(load_runs(b4, a.root, "baseline"), "plain LLM")
    onk = frame(load_runs(a.root / "step3_gwasmeta/status", a.root, "local"), "OnKoLoop")
    onk = onk[onk["mode"] == "paper"] if not onk.empty else onk
    gb = base[base.get("kind") == "gwasmeta"] if not base.empty else base
    both = pd.concat([x for x in (gb, onk) if not x.empty])
    out = both.groupby(["model", "system"])[SHARED].mean().reset_index() if not both.empty else pd.DataFrame()
    out.to_csv(a.out_dir / "baseline_vs_onkoloop.csv", index=False)
    md = ["# Step 4: OnKoLoop vs plain-LLM baseline (GWASMeta, paper mode)\n",
          "Same model, same evidence attachment and critic. Positive delta = OnKoLoop higher.\n",
          "| Model | Overall: baseline | Overall: OnKoLoop | Delta | Support Δ | Falsifiability Δ | Evidence coverage Δ |", "|---|---|---|---|---|---|---|"]
    if not out.empty:
        w = out.pivot(index="model", columns="system", values=SHARED)
        for m in w.index:
            def g(c, s): return w.loc[m, (c, s)] if (c, s) in w.columns else float("nan")
            d = lambda c: g(c, "OnKoLoop") - g(c, "plain LLM")
            md.append(f"| {m} | {g('mean_overall_score','plain LLM'):.3f} | {g('mean_overall_score','OnKoLoop'):.3f} | {d('mean_overall_score'):+.3f} | {d('mean_support'):+.3f} | {d('mean_falsifiability'):+.3f} | {d('mean_evidence_coverage'):+.3f} |")
    # flawed vs comparator for the baseline
    pb = base[base.get("kind") == "pair"] if not base.empty else base
    key = (Path(__file__).resolve().parents[2] / "manuscript/validation_pairs/pairs_key.tsv")
    if not pb.empty and key.is_file():
        k = pd.read_csv(key, sep="\t")[["code", "arm"]]
        pb = pb.drop(columns=["arm"], errors="ignore").merge(k, left_on="pair_code", right_on="code")
        rows = []
        for m, g in pb.groupby("model"):
            piv = g.groupby(["pair_id", "arm"])["mean_overall_score"].mean().unstack()
            if {"flawed", "comparator"} <= set(piv.columns):
                d = (piv["comparator"] - piv["flawed"]).dropna()
                rows.append(dict(model=m, system="plain LLM", n_pairs=len(d), mean_diff=d.mean(), n_comparator_higher=int((d > 0).sum())))
        pd.DataFrame(rows).to_csv(a.out_dir / "baseline_pairs_separation.csv", index=False)
        md.append("\nFlawed vs comparator (baseline): see baseline_pairs_separation.csv; compare with pairs_separation_summary.csv (OnKoLoop).")
    (a.out_dir / "baseline_summary.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); return 0
if __name__ == "__main__": raise SystemExit(main())
