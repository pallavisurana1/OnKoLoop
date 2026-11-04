#!/usr/bin/env python3
"""Experiment 1: do OnKoLoop's audit metrics separate flawed papers from their matched comparators?

Joins run status (step2_retracted_pairs/status) with manuscript/validation_pairs/pairs_key.tsv (arm
is recorded). For every model x metric: paired difference (comparator - flawed) across the
pairs, bootstrap 95% CI over pairs, concordance (#pairs where comparator scores higher) and a
two-sided exact sign test. With 5 pairs the smallest attainable two-sided p is 0.0625, so the
result is reported as concordance + effect size, never as a significance claim by itself.
"""
from __future__ import annotations
import argparse, json, math, random, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from runs import QUALITY, load_runs

METRICS = ["mean_overall_score", "mean_support", "mean_evidence_coverage", "source_claim_link_rate",
           "comparison_gate_pass_rate", "mean_falsifiability", "n_hypotheses"]

def sign_p(k: int, n: int) -> float:
    if n == 0: return float("nan")
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def boot_ci(x, n=5000, seed=7):
    rng = random.Random(seed); x = list(x)
    if len(x) < 2: return (float("nan"),) * 2
    means = sorted(sum(rng.choices(x, k=len(x))) / len(x) for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n)]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True); ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=1); ap.add_argument("--pairs-dir", type=Path)
    a = ap.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv((a.pairs_dir or Path(__file__).resolve().parents[2] / "manuscript/validation_pairs") / "pairs_key.tsv", sep="\t")[["code", "pair_id", "arm"]]
    runs = load_runs(a.root / "step2_retracted_pairs/status", a.root)
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("hypotheses", "results")} for r in runs])
    if df.empty:
        print("no pair runs found"); return 1
    df = df.drop(columns=["arm", "pair_id"], errors="ignore").merge(key, left_on="pair_code", right_on="code", how="left")
    if df["arm"].isna().any(): raise SystemExit("run with unknown pair code")
    for c in METRICS: df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_csv(a.out_dir / "pairs_all_runs.csv", index=False)
    n_expected = len(key) * df["model_tag"].nunique() * a.repeats
    done = df[df.status == "complete"]
    out = []
    for model, g in done.groupby("model_label"):
        for m in METRICS:
            piv = g.groupby(["pair_id", "arm"])[m].mean().unstack()
            if not {"flawed", "comparator"} <= set(piv.columns): continue
            d = (piv["comparator"] - piv["flawed"]).dropna()
            if d.empty: continue
            k = int((d > 0).sum()); ties = int((d == 0).sum()); n = len(d) - ties
            lo, hi = boot_ci(d)
            out.append(dict(model=model, metric=QUALITY.get(m, m), n_pairs=len(d), mean_diff=d.mean(),
                            ci_lo=lo, ci_hi=hi, n_comparator_higher=k, n_ties=ties,
                            concordance=k / len(d), sign_test_p=sign_p(k, n)))
    summ = pd.DataFrame(out); summ.to_csv(a.out_dir / "pairs_separation_summary.csv", index=False)
    (a.out_dir / "pairs_summary.json").write_text(json.dumps({
        "expected_runs": n_expected, "completed_runs": int(len(done)),
        "note": "Arm labels were never shown to the models; paired differences are descriptive "
                "(n=5 pairs, min two-sided sign-test p = 0.0625)."}, indent=2) + "\n")
    ov = summ[summ.metric == "Overall score"] if not summ.empty else summ
    md = ["# Experiment 1: flawed vs matched comparator papers\n",
          f"{len(done)} of {n_expected} runs completed. Difference = comparator minus flawed (positive = OnKoLoop scored the flawed paper lower, as expected).\n",
          "| Model | Metric | Mean diff | 95% CI | Pairs comparator higher | Sign-test p |", "|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        md.append(f"| {r.model} | {r.metric} | {r.mean_diff:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.n_comparator_higher}/{r.n_pairs} | {r.sign_test_p:.3f} |")
    if not ov.empty:
        best = ov.sort_values("concordance", ascending=False).iloc[0]
        md.append(f"\nOverall score: {int((ov.concordance >= .8).sum())}/{len(ov)} models rank the comparator paper higher in >=80% of pairs; best {best.model} ({best.n_comparator_higher}/{best.n_pairs}).")
    md.append("\nDescriptive only: n=5 pairs (min two-sided sign-test p = 0.0625).")
    (a.out_dir / "pairs_summary.md").write_text("\n".join(md) + "\n")
    print(summ.to_string(index=False) if not summ.empty else "no complete paired runs")
    return 0
if __name__ == "__main__": raise SystemExit(main())
