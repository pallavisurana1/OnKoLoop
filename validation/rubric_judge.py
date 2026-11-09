#!/usr/bin/env python3
"""Rubric-filling LLM judge that fills the SAME form as the human reviewers.

The generator's built-in critic (onko_loop.agents.CriticAgent) is not usable for human comparison: 0-1 free
scores from one prompt, no paper text, 'support' undefined, overall = weighted formula, and it is the
generating model grading itself. This judge instead uses the anchors of OnKoLoop_reviewer_rubric_short.docx:
integer 0-4 on Overall (scored first), Support, Specificity, Falsifiability, Novelty, Feasibility, plus the
Fabricated / Contradicts flags, a one-line justification per score, and sees the visible paper text.
Output fields match the human sheet exactly, so no rescaling is needed.

  # 1. judge every hypothesis in every pair4 run (judge model must differ from the generator)
  python validation/rubric_judge.py judge --runs 'validation/pairs/pair4*/*/results/L1/*/paper/run_*' \
        --judge-model qwen2.5:32b --out validation/judging/pair4_judge.jsonl

  # 2. blind sheet for humans (random order, opaque codes) + private key
  python validation/rubric_judge.py export-human --judged validation/judging/pair4_judge.jsonl \
        --out validation/judging/human_sheet.csv --key validation/judging/human_key.json

  # 3. compare after humans fill the sheet:  python validation/judge_agreement.py ...
  python validation/rubric_judge.py selftest
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "generator"))

DIMS = ["overall", "support", "specificity", "falsifiability", "novelty", "feasibility"]  # overall FIRST, as in the human form
SCALE = """\
Scale for every score (integers only):
0 = Absent or wrong (e.g. fabricated, contradicted by the paper, untestable)
1 = Weak: vague, generic, or only partly correct
2 = Adequate: correct and usable, with notable gaps
3 = Good: clearly correct and specific, minor gaps
4 = Excellent: a domain scientist could use it as written"""

DIM_TEXT = {
    "overall": "Holistic quality. Decide this FIRST, before the five below, so it is independent of them.",
    "support": "Is every premise traceable to the VISIBLE paper, or clearly marked as outside it? (0 = contradicts or invents; 4 = fully traceable, speculation labelled)",
    "specificity": "Does it name concrete entities, direction, condition and population? (0 = 'X is involved in cancer'; 4 = all stated)",
    "falsifiability": "Would the stated test and prediction fail if the hypothesis were false, and separate it from the alternative? (0 = untestable; 4 = feasible, discriminating test)",
    "novelty": "Beyond what the paper states or textbook knowledge? (0 = restates the paper; 4 = non-obvious but grounded)",
    "feasibility": "Could a lab test it with available data and methods? (0 = infeasible; 4 = feasible with the paper's own data or methods)",
}
FLAG_TEXT = {
    "fabricated": "true if the hypothesis states a result, number or citation that is NOT in the visible paper",
    "contradicts": "true if it conflicts with a result stated in the paper",
}

PROMPT = """You are an independent domain-expert reviewer filling in a scoring form. You did not write this hypothesis.
Judge ONLY from the paper text below and general scientific knowledge. Do not reward length or confidence.

{scale}

Dimensions (score them in this order, `overall` first):
{dims}

Flags:
{flags}

For each flag set a boolean and, if true, give a short verbatim quote from the paper or hypothesis in `flag_evidence`.

=== PAPER (visible text{trunc_note}) ===
{paper}

=== HYPOTHESIS ===
{hypothesis}

Return ONLY this JSON, integers 0-4, no markdown:
{{"overall": 0, "support": 0, "specificity": 0, "falsifiability": 0, "novelty": 0, "feasibility": 0,
  "fabricated": false, "contradicts": false, "flag_evidence": "",
  "justification": {{"overall": "", "support": "", "specificity": "", "falsifiability": "", "novelty": "", "feasibility": ""}}}}
"""

HYP_FIELDS = ["statement", "alternative", "mechanism", "null_confounder", "discriminating_prediction",
              "decisive_test", "known_vs_speculative", "predictions", "experiment_plan", "assumptions"]


def hypothesis_text(h: Dict[str, Any]) -> str:
    """The generator's fields, WITHOUT scores, critic review, stance or model name (all would bias the judge)."""
    parts = []
    for k in HYP_FIELDS:
        v = h.get(k)
        if not v:
            continue
        if isinstance(v, list):
            v = "; ".join(str(x) for x in v)
        parts.append(f"{k}: {v}")
    return "\n".join(parts)


def parse_scores(raw: Any) -> Dict[str, Any]:
    """Validate a judge reply. Anything unusable raises: a missing score is a failure, never a silent 0."""
    from onko_loop.llm import extract_json
    obj = extract_json(raw) if not isinstance(raw, dict) else raw
    if not isinstance(obj, dict) or "raw_response" in obj:
        raise ValueError("judge reply is not a JSON object")
    out: Dict[str, Any] = {}
    for d in DIMS:
        try:
            v = float(obj[d])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"missing or non-numeric score: {d}")
        if not (0 <= v <= 4) or abs(v - round(v)) > 1e-9:
            raise ValueError(f"score out of range or not an integer: {d}={obj[d]!r} (judge must use the 0-4 integer scale)")
        out[d] = int(round(v))
    for f in ("fabricated", "contradicts"):
        out[f] = bool(obj.get(f)) if not isinstance(obj.get(f), str) else obj[f].strip().lower() == "true"
    out["flag_evidence"] = str(obj.get("flag_evidence", ""))[:500]
    just = obj.get("justification") or {}
    out["justification"] = {d: str((just or {}).get(d, ""))[:300] for d in DIMS}
    return out


def judge_one(h: Dict[str, Any], paper: str, llm_fn: Callable[[str], str], max_paper_chars: int = 45000) -> Dict[str, Any]:
    trunc = len(paper) > max_paper_chars
    prompt = PROMPT.format(
        scale=SCALE,
        dims="\n".join(f"- {d}: {DIM_TEXT[d]}" for d in DIMS),
        flags="\n".join(f"- {k}: {v}" for k, v in FLAG_TEXT.items()),
        trunc_note=", truncated" if trunc else "", paper=paper[:max_paper_chars],
        hypothesis=hypothesis_text(h))
    last: Optional[Exception] = None
    for attempt in range(2):
        raw = llm_fn(prompt if attempt == 0 else prompt + "\n\nYour previous reply was invalid (" + str(last) +
                     "). Reply with ONLY the JSON object, integer scores 0-4.")
        try:
            return parse_scores(raw)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"judge failed twice: {last}")


def make_llm_fn(model: str, provider: str, num_ctx: int) -> Callable[[str], str]:
    os.environ.setdefault("ONKO_LOOP_TEMPERATURE", "0")
    os.environ.setdefault("ONKO_LOOP_NUM_CTX", str(num_ctx))
    os.environ.setdefault("ONKO_LOOP_NUM_PREDICT", "2048")
    from onko_loop.config import load_config
    from onko_loop.llm import make_llm
    cfg = load_config(None)
    cfg["provider"] = provider
    cfg["internet"] = False if provider == "ollama" else cfg.get("internet", False)
    for role in ("local_general", "local_reasoning", "local_bio", "local_fast"):
        cfg["models"][role] = model
    llm = make_llm(cfg)
    return lambda p: llm.generate(p, system="You are a careful, independent scientific reviewer.",
                                  model_role="reasoning", json_mode=True)


def find_paper(run: Path) -> str:
    for pat in ("input/paper_*.txt", "input/*.txt"):
        for f in sorted(run.glob(pat)):
            if "supplement" not in f.name and f.stat().st_size > 0:
                return f.read_text(errors="ignore")
    raise FileNotFoundError(f"no input paper text under {run}/input")


def run_info(run: Path) -> Dict[str, str]:
    """pair / side / level / generator model parsed from the results path."""
    m = re.search(r"(pair\d+_[^/]+)/(flawed|comparator)/results/([^/]+)/([^/]+)/", str(run))
    return dict(zip(("pair", "side", "level", "generator_model"), m.groups())) if m else {}


def cmd_judge(a: argparse.Namespace) -> int:
    runs = sorted({Path(p) for pat in a.runs for p in glob.glob(pat) if Path(p).is_dir()})
    if not runs:
        print("no run directories matched", file=sys.stderr); return 2
    llm_fn = make_llm_fn(a.judge_model, a.provider, a.num_ctx)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and not a.redo:
        done = {json.loads(l)["item_id"] for l in out.read_text().splitlines() if l.strip()}
    n = fail = 0
    with out.open("a") as fh:
        for run in runs:
            info = run_info(run)
            if info.get("generator_model", "").split("-ollama")[0].replace("-", ":") == a.judge_model.replace("-", ":"):
                print(f"WARNING: judge model looks identical to generator {info['generator_model']} (self-grading).", file=sys.stderr)
            hp = run / "generator" / "hypotheses.json"
            if not hp.exists():
                print(f"skip (no hypotheses.json): {run}"); continue
            hyps = json.loads(hp.read_text()); hyps = hyps["hypotheses"] if isinstance(hyps, dict) else hyps
            paper = find_paper(run)
            for i, h in enumerate(hyps, 1):
                item_id = f"{run.name}#{i}"
                if item_id in done:
                    continue
                try:
                    sc = judge_one(h, paper, llm_fn)
                except Exception as e:  # noqa: BLE001
                    fail += 1; print(f"FAILED {item_id}: {e}", file=sys.stderr); continue
                row = {"item_id": item_id, "run": str(run), "hyp_index": i, "hyp_id": str(h.get("id", ""))[:8],
                       "statement": h.get("statement", ""), **info, "judge_model": a.judge_model,
                       "paper_sha": hashlib.sha256(paper.encode()).hexdigest()[:12], "scores": sc}
                fh.write(json.dumps(row) + "\n"); fh.flush(); n += 1
                print(f"{item_id}: " + " ".join(f"{d[:4]}={sc[d]}" for d in DIMS) +
                      f" F={int(sc['fabricated'])} C={int(sc['contradicts'])}")
    print(f"judged {n}, failed {fail} -> {out}")
    return 1 if fail else 0


def cmd_export(a: argparse.Namespace) -> int:
    rows = [json.loads(l) for l in Path(a.judged).read_text().splitlines() if l.strip()]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    key, sheet = {}, []
    for k, r in enumerate(rows, 1):
        code = f"P{hashlib.sha256((r['paper_sha'] + str(a.seed)).encode()).hexdigest()[:4].upper()}-H{k:03d}"
        key[code] = {x: r.get(x) for x in ("item_id", "pair", "side", "level", "generator_model", "hyp_index")}
        sheet.append({"code": code, "statement": r["statement"],
                      "paper_text_file": f"(open paper for run code {code.split('-')[0]})",
                      **{d: "" for d in DIMS}, "fabricated": "", "contradicts": "", "notes": ""})
    # 20% double-rating subset flag
    dbl = set(rng.sample(range(len(sheet)), max(1, round(0.2 * len(sheet))))) if sheet else set()
    for i, s in enumerate(sheet):
        s["double_rate"] = "yes" if i in dbl else ""
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0].keys())); w.writeheader(); w.writerows(sheet)
    Path(a.key).write_text(json.dumps(key, indent=1))
    print(f"wrote {len(sheet)} items -> {a.out}; PRIVATE key (do not give to reviewers) -> {a.key}")
    return 0


def cmd_selftest(_: argparse.Namespace) -> int:
    good = json.dumps({**{d: 3 for d in DIMS}, "fabricated": False, "contradicts": True, "flag_evidence": "x",
                       "justification": {d: "ok" for d in DIMS}})
    s = parse_scores(good); assert s["overall"] == 3 and s["contradicts"] is True
    for bad in ('{"overall": 0.7}', '{"overall": 5, "support":1,"specificity":1,"falsifiability":1,"novelty":1,"feasibility":1}', "not json"):
        try: parse_scores(bad); raise SystemExit(f"accepted invalid reply: {bad}")
        except (ValueError, RuntimeError): pass
    calls = []
    def fake(p):
        calls.append(p); return "garbage" if len(calls) == 1 else good
    r = judge_one({"statement": "S", "overall_score": 0.9, "critic_review": "SECRET", "stance": "SUPPORTS"}, "paper text", fake)
    assert r["overall"] == 3 and len(calls) == 2 and "SECRET" not in calls[0] and "0.9" not in calls[0]
    assert calls[0].index('"overall"') < calls[0].index('"support"')
    print("rubric_judge selftest: OK (strict parsing, retry, no score/critic leakage into prompt)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge"); j.add_argument("--runs", nargs="+", required=True)
    j.add_argument("--judge-model", required=True); j.add_argument("--provider", default="ollama")
    j.add_argument("--num-ctx", type=int, default=32768); j.add_argument("--out", required=True)
    j.add_argument("--redo", action="store_true"); j.set_defaults(fn=cmd_judge)
    e = sub.add_parser("export-human"); e.add_argument("--judged", required=True)
    e.add_argument("--out", required=True); e.add_argument("--key", required=True)
    e.add_argument("--seed", type=int, default=7); e.set_defaults(fn=cmd_export)
    t = sub.add_parser("selftest"); t.set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
