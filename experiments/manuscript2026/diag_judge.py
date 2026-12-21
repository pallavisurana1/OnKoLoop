#!/usr/bin/env python3
"""Show exactly what the fixed judge (judge.json) returns for a critic-style scoring request.

The IDO1 runs failed with "critic returned unparseable or non-numeric output twice". This sends a
short scoring prompt to the judge, with and without JSON mode, and prints the raw reply, so we can
see whether it is empty (reasoning model used up max_tokens), wrapped in prose/markdown, or an error.

  cd experiments/manuscript2026 && python diag_judge.py [--judge other_judge.json] [--max-tokens 8192]
"""
from __future__ import annotations

import argparse
import json

import common

PROMPT = """You are a strict peer reviewer. Score this cancer hypothesis.

Hypothesis: IDO1 inhibition with epacadostat increases intratumoral CD8+ T-cell infiltration in
high-grade serous ovarian cancer, but compensatory tryptophan catabolism limits clinical benefit.

Return JSON only with numeric scores between 0 and 1:
{"novelty": 0.0, "feasibility": 0.0, "support": 0.0, "falsifiability": 0.0, "specificity": 0.0,
 "risk": 0.0, "brief_review": "...", "rejection_risks": ["..."]}"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge"); ap.add_argument("--max-tokens", type=int)
    args = ap.parse_args()
    judge = common.load_judge(args.judge)
    if args.max_tokens:
        judge.setdefault("litellm", {})["max_tokens"] = args.max_tokens
    print(f"judge: {judge.get('provider')}/{judge.get('model')}  settings: {judge.get('litellm', {})}")
    llm = common.make_judge_llm(judge)
    from onkoloop.llm import extract_json
    for json_mode in (True, False):
        print(f"\n=== json_mode={json_mode}")
        try:
            raw = llm.generate(PROMPT, system="You are a strict peer reviewer. Return JSON only.",
                               model_role="reasoning", json_mode=json_mode)
            print(f"raw reply ({len(raw)} chars): {raw[:1500]!r}")
            obj = extract_json(raw)
            ok = isinstance(obj, dict) and all(isinstance(obj.get(k), (int, float)) for k in
                                               ("novelty", "feasibility", "support", "falsifiability", "specificity"))
            print(f"parsed: {json.dumps(obj)[:600]}")
            print("RESULT: usable scores" if ok else "RESULT: NOT usable (this is what makes the critic fail)")
        except Exception as exc:
            print(f"ERROR: {type(exc).__name__}: {str(exc)[:800]}")
    usage = getattr(llm, "cfg", {}).get("_llm_usage", [])
    if usage:
        print("\nreported usage:", [{k: u.get(k) for k in ("prompt_tokens", "completion_tokens", "wall_seconds")} for u in usage])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
