#!/usr/bin/env python3
"""Rank models on the benchmark stage (SciFact + BioDSA-1K) and pick the top K for the IDO1 runs.

Score = mean of SciFact macro-F1 and BioDSA-1K macro-F1 (both 0-1, class-balanced). A model is
eligible only if both benchmarks covered at least --min-complete of the tasks the best-covered
model finished, so a model cut short by a free-tier daily cap is not ranked on a partial subset.
The judge model in judge.json is never selected (it must stay independent of the generators).
95% bootstrap intervals are computed from the saved per-item predictions; if the K-th and the
(K+1)-th models' intervals overlap, the output says so (the cut is then not statistically clear).

  python select_top.py [--k 3] [--min-complete 0.9] [--results R]
Writes <results>/../selection/{leaderboard.csv, top_models.txt, selection.json}.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import common

SF_LABELS = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]
BD_LABELS = ["supported", "not_supported", "not_verifiable"]


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r.get("pair_id") or r.get("task_id")] = r  # last write wins (resumed runs)
    return list(rows.values())


def macro_f1(gold: List[str], pred: List[str], labels: List[str]) -> float:
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def pairs_for(results: Path, key: str):
    sf_rows = _jsonl(results / "scifact" / key / "predictions.jsonl")
    bd_rows = _jsonl(results / "biodsa1k" / key / "predictions.jsonl")
    sf = [(r["gold_label"], r.get("pred_label") or "NOT_ENOUGH_INFO") for r in sf_rows]
    bd = [(r["label"], r.get("decision") or "not_verifiable") for r in bd_rows]
    n_sf_valid = sum(1 for r in sf_rows if not r.get("error"))
    n_bd_valid = sum(1 for r in bd_rows if r.get("decision") and not r.get("error"))
    return sf, bd, n_sf_valid, n_bd_valid


def score(sf, bd) -> Optional[float]:
    if not sf or not bd:
        return None
    return 0.5 * macro_f1([g for g, _ in sf], [p for _, p in sf], SF_LABELS) + \
        0.5 * macro_f1([g for g, _ in bd], [p for _, p in bd], BD_LABELS)


def bootstrap(sf, bd, n: int = 1000, seed: int = 5):
    if not sf or not bd:
        return None, None
    rng = random.Random(seed)
    vals = sorted(score([rng.choice(sf) for _ in sf], [rng.choice(bd) for _ in bd]) for _ in range(n))
    return round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)


def status_of(results: Path, task_dir: str, key: str) -> str:
    try:
        return json.loads((results / task_dir / key / "run_record.json").read_text()).get("status", "?")
    except Exception:
        return "not_run"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-complete", type=float, default=0.9)
    ap.add_argument("--results"); ap.add_argument("--registry"); ap.add_argument("--judge")
    ap.add_argument("--include", help="comma-separated keys to always include (manual override)")
    args = ap.parse_args()
    results = common.results_root(args.results)
    models = common.load_registry(args.registry)
    try:
        judge_id = common.load_judge(args.judge).get("model", "")
    except Exception:
        judge_id = ""
    rows = []
    for key, m in models.items():
        sf, bd, n_sf_valid, n_bd_valid = pairs_for(results, key)
        sc = score(sf, bd) if (n_sf_valid and n_bd_valid) else None
        rows.append({"model": key, "label": m.label, "group": m.group, "backend": m.backend,
                     "free_tier": m.free_tier, "n_scifact": n_sf_valid, "n_biodsa": n_bd_valid,
                     "scifact_status": status_of(results, "scifact", key),
                     "biodsa_status": status_of(results, "biodsa1k", key),
                     "scifact_macro_f1": round(macro_f1([g for g, _ in sf], [p for _, p in sf], SF_LABELS), 4) if n_sf_valid else None,
                     "biodsa_macro_f1": round(macro_f1([g for g, _ in bd], [p for _, p in bd], BD_LABELS), 4) if n_bd_valid else None,
                     "score": None if sc is None else round(sc, 4),
                     "is_judge": bool(judge_id) and (judge_id.endswith(m.model) or judge_id == m.litellm_id),
                     "_sf": sf, "_bd": bd})
    need_sf = max((r["n_scifact"] for r in rows), default=0)
    need_bd = max((r["n_biodsa"] for r in rows), default=0)
    for r in rows:
        complete = (need_sf and r["n_scifact"] >= args.min_complete * need_sf) and \
                   (need_bd and r["n_biodsa"] >= args.min_complete * need_bd)
        failed_tasks = [t for t, s in (("SciFact", r["scifact_status"]), ("BioDSA", r["biodsa_status"]))
                        if s == "failed"]
        reasons = []
        if failed_tasks:
            reasons.append(f"{'/'.join(failed_tasks)} status=failed")
        if not complete:
            reasons.append(f"incomplete ({r['n_scifact']}/{need_sf} SciFact, {r['n_biodsa']}/{need_bd} BioDSA)")
        if r["is_judge"]:
            reasons.append("is the fixed judge")
        r["eligible"] = bool(complete) and not failed_tasks and not r["is_judge"]
        r["note"] = "; ".join(reasons)
        r["ci_low"], r["ci_high"] = bootstrap(r["_sf"], r["_bd"]) if r["eligible"] else (None, None)
    ranked = sorted([r for r in rows if r["eligible"]], key=lambda r: -r["score"])
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    top = [r["model"] for r in ranked[: args.k]]
    if args.include:
        top += [k for k in args.include.split(",") if k and k not in top]
    clear = None
    if len(ranked) > args.k and ranked[args.k - 1]["ci_low"] is not None:
        clear = ranked[args.k - 1]["ci_low"] > ranked[args.k]["ci_high"]

    out = results.parent / "selection"
    out.mkdir(parents=True, exist_ok=True)
    table = [{k: v for k, v in r.items() if not k.startswith("_")} for r in
             ranked + [r for r in rows if not r["eligible"]]]
    common.append_csv(out / "leaderboard.csv", table)
    (out / "top_models.txt").write_text("\n".join(top) + ("\n" if top else ""))
    common.write_json(out / "selection.json", {
        "created": datetime.now(timezone.utc).isoformat(), "k": args.k, "top_models": top,
        "score": "mean(SciFact macro-F1, BioDSA-1K macro-F1)", "min_complete": args.min_complete,
        "items": {"scifact": need_sf, "biodsa1k": need_bd}, "cut_is_statistically_clear": clear,
        "judge": judge_id})

    print(f"{'rank':>4}  {'model':20s} {'score':>6} {'95% CI':>15} {'SciFact F1':>10} {'BioDSA F1':>9}  n(SF/BD)  note")
    for r in table:
        ci = f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]" if r.get("ci_low") is not None else ""
        f = lambda v: f"{v:.3f}" if v is not None else "  -  "
        print(f"{r.get('rank', ''):>4}  {r['model'][:20]:20s} {f(r['score']):>6} {ci:>15} {f(r['scifact_macro_f1']):>10} "
              f"{f(r['biodsa_macro_f1']):>9}  {r['n_scifact']}/{r['n_biodsa']}  {r['note']}")
    print(f"\nTop {args.k}: {', '.join(top) or '(none eligible yet)'}  ->  {out / 'top_models.txt'}")
    if clear is False:
        print(f"Note: the #{args.k} and #{args.k + 1} models' 95% intervals overlap; the cut is not statistically clear.")
    if not top:
        print("No model is eligible yet: wait for the benchmark jobs (or resubmit ones stopped by a daily quota).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
