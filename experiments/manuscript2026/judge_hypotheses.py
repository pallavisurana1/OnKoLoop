#!/usr/bin/env python3
"""Phase 2 of IDO1: score every saved hypothesis with ONE fixed judge, in a separate job.

Phase 1 (`pipeline.sh run-top` / submit.sh --tasks hypotheses) generates hypotheses with judging
deferred (placeholder judge), so each GPU job holds only the model under test. This script then
loads only the judge (judge.json, e.g. gpt-oss:120b on Ollama) and scores all cards:

- blinded: the judge never sees which model wrote a card; cards are shuffled across models/reps
- same rubric and decoding for every card (temperature 0); JSON parsed, one repair attempt
- resumable: every score is appended to <results>/judging/<judge>/scores.jsonl and skipped next time
- writes hypotheses_judged.json next to each hypotheses.json (re-ranked by the judge's score);
  collect.py uses it automatically when present

  python judge_hypotheses.py [--results R] [--judge judge.json] [--paper ido1] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import common

MS_STAGE = "Critical review (phase 2)"
RUBRIC_VERSION = "ms2026-judge-v1"
WEIGHTS = {"novelty": 0.18, "feasibility": 0.16, "support": 0.22, "falsifiability": 0.18,
           "specificity": 0.16, "risk_inverse": 0.10}  # onkoloop default scoring_weights
DIMS = ("novelty", "feasibility", "support", "falsifiability", "specificity", "risk")

PROMPT = """You are a strict peer reviewer for a cancer biology journal. Score ONE hypothesis card
that was generated from a published paper. Judge it on its own merits.

Source claim from the paper:
{claim}

Hypothesis: {statement}
Competing alternative: {alternative}
Proposed mechanism: {mechanism}
Confounder it must rule out: {confounder}
Decisive test: {test}
Predictions: {predictions}
Evidence retrieved for it: {evidence}

Score each item from 0 to 1 (two decimals):
- novelty: goes beyond restating the source claim
- feasibility: the decisive test can realistically be run
- support: consistency with the source paper and the retrieved evidence
- falsifiability: clear outcome that would refute it
- specificity: concrete entities, direction, and conditions
- risk: chance it is wrong or overclaims (higher = riskier)

Return JSON only:
{{"novelty": 0.00, "feasibility": 0.00, "support": 0.00, "falsifiability": 0.00, "specificity": 0.00,
  "risk": 0.00, "brief_review": "<two sentences>", "rejection_risks": ["<short>"]}}"""


def _txt(v: Any, n: int = 600) -> str:
    if isinstance(v, list):
        v = "; ".join(str(x) for x in v)
    return " ".join(str(v or "—").split())[:n]


def card_prompt(h: Dict[str, Any]) -> str:
    ev = h.get("evidence") or []
    ev_txt = "; ".join(f"[{e.get('label', 'NEUTRAL')}] {_txt(e.get('text'), 160)}" for e in ev[:4]) or "none"
    return PROMPT.format(claim=_txt(h.get("source_claim_summary")), statement=_txt(h.get("statement")),
                         alternative=_txt(h.get("alternative")), mechanism=_txt(h.get("mechanism")),
                         confounder=_txt(h.get("null_confounder")), test=_txt(h.get("decisive_test")),
                         predictions=_txt(h.get("predictions"), 400), evidence=ev_txt)


def parse_scores(raw: str) -> Optional[Dict[str, Any]]:
    from onkoloop.llm import extract_json
    obj = extract_json(raw or "")
    if not isinstance(obj, dict):
        return None
    out: Dict[str, Any] = {}
    for d in DIMS:
        v = obj.get(d)
        try:
            v = float(str(v).strip().rstrip("%"))
        except Exception:
            return None
        if v > 1.0:  # tolerate 0-10 or 0-100 scales
            v = v / 100 if v > 10 else v / 10
        out[d] = max(0.0, min(1.0, v))
    out["brief_review"] = str(obj.get("brief_review", ""))[:600]
    out["rejection_risks"] = [str(x)[:200] for x in (obj.get("rejection_risks") or [])][:5]
    return out


def overall(s: Dict[str, float]) -> float:
    return round(sum(WEIGHTS[k] * (1 - s["risk"] if k == "risk_inverse" else s[k]) for k in WEIGHTS), 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results"); ap.add_argument("--judge"); ap.add_argument("--paper", default=None)
    ap.add_argument("--limit", type=int); ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    results = common.results_root(args.results)
    judge = common.load_judge(args.judge)
    jname = judge["model"].replace("/", "_").replace(":", "_")
    out_dir = results / "judging" / jname
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "scores.jsonl"
    done: Dict[str, Dict[str, Any]] = {}
    if scores_path.is_file():
        for line in scores_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("scores"):
                    done[r["key"]] = r

    runs, cards = [], []
    for rec_path in sorted((results / "hypotheses").rglob("run_record.json")):
        rec = json.loads(rec_path.read_text())
        if rec.get("status") != "ok" or (args.paper and rec.get("paper_stem") != args.paper):
            continue
        hyp_path = rec_path.parent / "hypotheses.json"
        if not hyp_path.is_file():
            continue
        payload = json.loads(hyp_path.read_text())
        gen = rec["model"]["key"]
        if gen and judge["model"].endswith(rec["model"]["model"]):
            print(f"[skip] {gen}: same model as the judge (no self-judging)"); continue
        runs.append((rec_path.parent, payload))
        for h in payload.get("hypotheses", []):
            key = f"{rec_path.parent.relative_to(results)}::{h.get('id')}"
            cards.append((key, h))
    todo = [(k, h) for k, h in cards if k not in done]
    random.Random(args.seed).shuffle(todo)  # blind order across models and replicates
    if args.limit:
        todo = todo[: args.limit]
    print(f"[judge] {judge['provider']}/{judge['model']}  runs={len(runs)} cards={len(cards)} "
          f"done={len(done)} todo={len(todo)}", flush=True)

    common.instrument_llms(); common.reset_call_stats()
    usage_cfg: Dict[str, Any] = {}
    llm = common.make_judge_llm(judge, usage_cfg=usage_cfg)
    started = time.perf_counter()
    with common.GpuSampler() as gpu, scores_path.open("a") as fh:
        for i, (key, h) in enumerate(todo, 1):
            prompt = card_prompt(h)
            scores, raw, err = None, "", None
            for attempt in range(2):
                try:
                    raw = llm.generate(prompt if attempt == 0 else prompt + "\n\nYour previous reply was not valid. "
                                       "Return ONLY the JSON object with numeric scores.",
                                       system="You are a strict peer reviewer. Return JSON only.",
                                       model_role="reasoning", json_mode=True)
                    scores = parse_scores(raw)
                    if scores:
                        break
                except common.QuotaExhausted:
                    raise
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
            row = {"key": key, "hypothesis_id": h.get("id"), "judge": judge["model"], "rubric": RUBRIC_VERSION,
                   "scores": scores, "overall": overall(scores) if scores else None,
                   "error": None if scores else (err or f"unparseable: {str(raw)[:300]}")}
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if scores:
                done[key] = row
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} judged", flush=True)

    # write hypotheses_judged.json per run (re-ranked by the judge's overall score)
    n_written = 0
    for run_dir, payload in runs:
        rel = run_dir.relative_to(results)
        judged = []
        for h in payload.get("hypotheses", []):
            r = done.get(f"{rel}::{h.get('id')}")
            h2 = dict(h)
            if r:
                s = r["scores"]
                h2.update({f"{d}_score": s[d] for d in DIMS}, overall_score=r["overall"],
                          critic_review=s["brief_review"], rejection_risks=s["rejection_risks"],
                          judge_metadata={"provider": judge["provider"], "model": judge["model"],
                                          "rubric_version": RUBRIC_VERSION, "phase": 2})
            else:
                h2["overall_score"] = None
            judged.append(h2)
        judged.sort(key=lambda x: -(x["overall_score"] if x["overall_score"] is not None else -1))
        common.write_json(run_dir / "hypotheses_judged.json",
                          {**payload, "hypotheses": judged,
                           "judging": {"judge": judge, "rubric_version": RUBRIC_VERSION, "blinded": True,
                                       "n_scored": sum(x["overall_score"] is not None for x in judged)}})
        n_written += 1
    common.write_json(out_dir / "run_record.json", {
        "task": "judge", "status": "ok" if all(k in done for k, _ in cards) else "partial",
        "judge": judge, "n_cards": len(cards), "n_scored": sum(k in done for k, _ in cards),
        "wall_seconds": round(time.perf_counter() - started, 2), "gpu": gpu.summary(common.allocated_gpus()),
        "calls": common.call_stats(), "usage": common.usage_summary(usage_cfg.get("_llm_usage", []))})
    missing = sum(k not in done for k, _ in cards)
    print(f"DONE judge: scored {len(cards) - missing}/{len(cards)} cards; wrote {n_written} hypotheses_judged.json"
          + (f"; {missing} unscored (rerun to retry)" if missing else ""), flush=True)
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
