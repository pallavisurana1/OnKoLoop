#!/usr/bin/env python3
"""Judge-vs-human agreement, as specified in the reviewer rubric: weighted kappa per dimension, Spearman on overall,
Bland-Altman for judge bias, and human-human agreement as the ceiling. Pure Python (no scipy).

  python validation/judge_agreement.py --judged validation/judging/pair4_judge.jsonl \
      --key validation/judging/human_key.json \
      --human validation/judging/human_A.csv [--human validation/judging/human_B.csv] [--out report.json]
  python validation/judge_agreement.py selftest
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DIMS = ["overall", "support", "specificity", "falsifiability", "novelty", "feasibility"]


def qwk(a: Sequence[int], b: Sequence[int], k: int = 5) -> Optional[float]:
    """Quadratic weighted kappa on a 0..k-1 scale."""
    n = len(a)
    if n == 0:
        return None
    O = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[x][y] += 1
    ra = [sum(O[i]) for i in range(k)]; cb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = ((i - j) ** 2) / ((k - 1) ** 2)
            num += w * O[i][j]; den += w * ra[i] * cb[j] / n
    return None if den == 0 else 1 - num / den


def _ranks(x: Sequence[float]) -> List[float]:
    order = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) < 3:
        return None
    ra, rb = _ranks(a), _ranks(b); ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra)); vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return None if va == 0 or vb == 0 else cov / (va * vb)


def bland_altman(judge: Sequence[float], human: Sequence[float]) -> Dict[str, Optional[float]]:
    d = [j - h for j, h in zip(judge, human)]
    if len(d) < 2:
        return {"n": len(d), "bias": None, "sd": None, "loa_low": None, "loa_high": None}
    m = sum(d) / len(d); sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
    return {"n": len(d), "bias": m, "sd": sd, "loa_low": m - 1.96 * sd, "loa_high": m + 1.96 * sd}


def read_human(path: str) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            vals = {}
            for d in DIMS:
                v = (r.get(d) or "").strip()
                if v == "":
                    break
                vals[d] = int(float(v))
                if not 0 <= vals[d] <= 4:
                    raise ValueError(f"{path}: {r['code']} {d}={v} outside 0-4")
            else:
                vals["fabricated"] = (r.get("fabricated") or "").strip().lower() in ("1", "true", "yes", "y", "x")
                vals["contradicts"] = (r.get("contradicts") or "").strip().lower() in ("1", "true", "yes", "y", "x")
                out[r["code"]] = vals
    return out


def compare(a: Dict[str, Dict], b: Dict[str, Dict]) -> Dict[str, Dict]:
    codes = sorted(set(a) & set(b)); res: Dict[str, Dict] = {"n_items": {"n": len(codes)}}
    for d in DIMS:
        x = [a[c][d] for c in codes]; y = [b[c][d] for c in codes]
        res[d] = {"qwk": qwk(x, y), "spearman": spearman(x, y), "exact_agreement": (sum(i == j for i, j in zip(x, y)) / len(x)) if x else None,
                  **bland_altman(x, y)}
    for f in ("fabricated", "contradicts"):
        x = [int(a[c][f]) for c in codes]; y = [int(b[c][f]) for c in codes]
        res[f] = {"agreement": (sum(i == j for i, j in zip(x, y)) / len(x)) if x else None,
                  "judge_rate": sum(x) / len(x) if x else None, "other_rate": sum(y) / len(y) if y else None}
    return res


def fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:6.2f}"


def report(title: str, r: Dict[str, Dict]) -> None:
    print(f"\n== {title} (n={r['n_items']['n']}) ==")
    print(f"{'dimension':15s}{'wKappa':>8s}{'Spearman':>10s}{'exact':>8s}{'BA bias':>9s}{'LoA low':>9s}{'LoA high':>9s}")
    for d in DIMS:
        x = r[d]; print(f"{d:15s}{fmt(x['qwk']):>8s}{fmt(x['spearman']):>10s}{fmt(x['exact_agreement']):>8s}{fmt(x['bias']):>9s}{fmt(x['loa_low']):>9s}{fmt(x['loa_high']):>9s}")
    for f in ("fabricated", "contradicts"):
        x = r[f]; print(f"{f:15s} agreement {fmt(x['agreement'])}  first-rater rate {fmt(x['judge_rate'])}  second-rater rate {fmt(x['other_rate'])}")


def load_judge(judged: str, key: str) -> Dict[str, Dict]:
    k = json.loads(Path(key).read_text()); by_item = {v["item_id"]: c for c, v in k.items()}
    out = {}
    for l in Path(judged).read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l); code = by_item.get(r["item_id"])
        if code:
            out[code] = {**{d: r["scores"][d] for d in DIMS}, "fabricated": r["scores"]["fabricated"], "contradicts": r["scores"]["contradicts"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("mode", nargs="?", default="run")
    ap.add_argument("--judged"); ap.add_argument("--key"); ap.add_argument("--human", action="append", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode == "selftest":
        return selftest()
    if not (a.judged and a.key and a.human):
        ap.error("--judged, --key and at least one --human are required")
    judge = load_judge(a.judged, a.key); humans = [read_human(h) for h in a.human]; out = {}
    for i, h in enumerate(humans):
        out[f"judge_vs_human{i + 1}"] = compare(judge, h); report(f"LLM judge vs human {i + 1}", out[f"judge_vs_human{i + 1}"])
    if len(humans) >= 2:
        out["human_vs_human"] = compare(humans[0], humans[1]); report("human vs human (the CEILING for the judge)", out["human_vs_human"])
        print("\nInterpretation: the judge is acceptable on a dimension if its weighted kappa vs humans is close to human-human kappa.")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


def selftest() -> int:
    assert abs(qwk([0, 1, 2, 3, 4] * 4, [0, 1, 2, 3, 4] * 4) - 1.0) < 1e-9
    assert qwk([0, 1, 2, 3, 4] * 4, [4, 3, 2, 1, 0] * 4) < 0
    assert abs(spearman([1, 2, 3, 4], [2, 4, 6, 8]) - 1.0) < 1e-9
    ba = bland_altman([3, 3, 4, 2], [2, 2, 3, 1]); assert abs(ba["bias"] - 1.0) < 1e-9 and ba["sd"] == 0
    print("judge_agreement selftest: OK"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
