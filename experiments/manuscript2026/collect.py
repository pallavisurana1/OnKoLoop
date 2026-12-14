#!/usr/bin/env python3
"""Turn run outputs into tidy tables for make_figures.py, and make blinded expert-review sheets.

  python collect.py tables  [--results R] [--out T] [--human ratings.csv ...]
  python collect.py review-sheets [--results R] [--out DIR] [--top 3]

tables writes (under T, default <results>/../tables):
  runs.csv               one row per run cell (all tasks): status, wall, tokens, calls, retries,
                         failures, GPU hours, peak GPU memory, cost
  stages.csv             LLM wall time / tokens per pipeline stage per run
  hypotheses.csv         one row per ranked hypothesis with audit metrics (+ expert ratings if given)
  hypothesis_runs.csv    per (paper, model, rep) means of the hypothesis metrics
  scifact.csv / scifact_confusion.json / pbench.csv / pbench_tasks.csv / biomni.csv
review-sheets writes blinded hypothesis_ratings.csv + pairwise_comparisons.csv for experts and a
separate review_key.csv (hypothesis -> model) that must not be shared with reviewers.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

import common

TOKEN = re.compile(r"[a-z][a-z0-9-]{2,}")
STOP = set("the and for with that this from are was were been into than then they their which while "
           "have has had not but also may might could would should via its our these those such".split())


def _json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _tokens(text: str) -> set:
    return {t for t in TOKEN.findall(str(text).lower()) if t not in STOP}


def distinction(statement: str, claims: Iterable[str]) -> Optional[float]:
    """1 - max Jaccard overlap between a hypothesis and the source claims it cites (lexical)."""
    h = _tokens(statement)
    sims = [len(h & _tokens(c)) / len(h | _tokens(c)) for c in claims if h and _tokens(c)]
    return round(1 - max(sims), 4) if sims else None


def prices() -> Dict[str, Dict[str, Any]]:
    import os
    return _json(Path(os.getenv("MS_PRICES") or common.HERE / "prices.json"))


def cost_usd(rec: Dict[str, Any], price: Dict[str, Any]) -> Optional[float]:
    usage, gpu = rec.get("usage") or {}, rec.get("gpu") or {}
    if "usd_per_mtok_in" in price:
        pin, pout = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if pin is None and pout is None:
            return None
        return round((pin or 0) / 1e6 * price["usd_per_mtok_in"] + (pout or 0) / 1e6 * price["usd_per_mtok_out"], 4)
    if price.get("usd_per_gpu_hour"):
        return round(float(gpu.get("gpu_hours") or 0) * float(price["usd_per_gpu_hour"]), 4)
    return None


def run_rows(results: Path) -> List[Dict[str, Any]]:
    rows, price = [], prices()
    for rec_path in sorted(results.rglob("run_record.json")):
        rec = _json(rec_path)
        m, u, g, c = rec.get("model", {}), rec.get("usage") or {}, rec.get("gpu") or {}, rec.get("calls") or {}
        rows.append({
            "task": rec.get("task"), "model": m.get("key"), "label": m.get("label"), "group": m.get("group"),
            "backend": m.get("backend"), "paper": rec.get("paper_stem", ""), "rep": rec.get("rep", ""),
            "status": rec.get("status"), "wall_seconds": rec.get("wall_seconds"),
            "llm_calls": u.get("generator_calls"), "judge_calls": u.get("judge_calls"),
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "judge_prompt_tokens": u.get("judge_prompt_tokens"),
            "judge_completion_tokens": u.get("judge_completion_tokens"),
            "retries": c.get("retries"), "failed_calls": c.get("failed_calls"),
            "gpu_hours": g.get("gpu_hours"), "ngpus": g.get("ngpus_allocated"),
            "gpu_names": ";".join(sorted(set(g.get("gpu_names") or []))),
            "peak_gpu_mem_gib": g.get("peak_gpu_mem_gib"), "mean_gpu_util": g.get("mean_gpu_util"),
            "cost_usd": cost_usd(rec, price.get(m.get("key"), {})),
            "slurm_job_id": (rec.get("job") or {}).get("slurm_job_id"), "path": str(rec_path.parent),
            "error": (rec.get("error") or "")[:300],
        })
    return rows


def stage_rows(results: Path) -> List[Dict[str, Any]]:
    rows = []
    for rec_path in sorted(results.rglob("run_record.json")):
        rec = _json(rec_path)
        if rec.get("status") != "ok":
            continue
        u = rec.get("usage") or {}
        llm_wall = float(u.get("llm_wall_seconds") or 0)
        base = {"task": rec.get("task"), "model": (rec.get("model") or {}).get("key"),
                "paper": rec.get("paper_stem", ""), "rep": rec.get("rep", "")}
        for stage, s in (u.get("by_stage") or {}).items():
            rows.append({**base, "stage": stage, **s})
        other = max(0.0, float(rec.get("wall_seconds") or 0) - llm_wall)
        rows.append({**base, "stage": "Non-LLM (retrieval, parsing, code execution, I/O)", "calls": 0,
                     "wall_seconds": round(other, 3), "prompt_tokens": 0, "completion_tokens": 0})
    return rows


def hypothesis_rows(results: Path) -> List[Dict[str, Any]]:
    from onkoloop import metrics as M
    rows = []
    for rec_path in sorted((results / "hypotheses").rglob("run_record.json")):
        rec = _json(rec_path)
        if rec.get("status") != "ok":
            continue
        judged = rec_path.parent / "hypotheses_judged.json"   # phase-2 scores (judge_hypotheses.py), if present
        payload = _json(judged if judged.is_file() else rec_path.parent / "hypotheses.json")
        claims = {c.get("id"): c.get("claim", "") for c in payload.get("run_meta", {}).get("source_claim_ledger", [])}
        for rank, h in enumerate(sorted(payload.get("hypotheses", []), key=lambda x: -float(x.get("overall_score") or 0)), 1):
            ns = SimpleNamespace(**{k: h.get(k) for k in ("statement", "mechanism", "predictions", "experiment_plan")})
            ns.evidence = [SimpleNamespace(label=str(e.get("label", "")), source=e.get("source", ""))
                           for e in h.get("evidence") or []]
            ns.statement, ns.mechanism = ns.statement or "", ns.mechanism or ""
            ns.predictions, ns.experiment_plan = ns.predictions or [], ns.experiment_plan or []
            bal = M.evidence_balance(ns)
            linked = [claims[c] for c in h.get("source_claim_ids") or [] if c in claims]
            rows.append({
                "paper": rec.get("paper_stem"), "model": rec["model"]["key"], "label": rec["model"]["label"],
                "group": rec["model"]["group"], "rep": rec.get("rep"), "rank": rank, "hypothesis_id": h.get("id"),
                "statement": h.get("statement"), "source_claim_ids": ";".join(h.get("source_claim_ids") or []),
                "source_claim_summary": h.get("source_claim_summary"), "mechanism": h.get("mechanism"),
                "null_confounder": h.get("null_confounder"), "decisive_test": h.get("decisive_test"),
                "evidence_support": bal["support"], "evidence_contradict": bal["contradict"],
                "evidence_neutral": bal["neutral"],
                "grounding": round(0.5 * M.evidence_coverage_score(ns) + 0.5 * (1.0 if linked else 0.0), 4),
                "bio_grounding": M.biological_grounding_score(ns), "testability": M.testability_score(ns),
                "controls": M.control_adequacy_score(ns), "distinction": distinction(h.get("statement", ""), linked),
                "comparison_gate_passed": bool((h.get("comparison_validation") or {}).get("passed")),
                "overall_score": h.get("overall_score"), "novelty_score": h.get("novelty_score"),
                "feasibility_score": h.get("feasibility_score"), "support_score": h.get("support_score"),
                "falsifiability_score": h.get("falsifiability_score"), "specificity_score": h.get("specificity_score"),
            })
    return rows


RANK = {"confirmed": 3, "partial": 2, "contradicted": 1, "not_found": 0}


def attach_validation(rows: List[Dict[str, Any]], path: Path) -> None:
    """Best database/literature status among the source claims each hypothesis builds on."""
    if not path.is_file():
        return
    status: Dict[tuple, str] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            status[(r["paper"], r["model"], str(r["rep"]), r["claim_id"])] = r["status"]
    for row in rows:
        found = [status.get((row["paper"], row["model"], str(row["rep"]), c))
                 for c in str(row.get("source_claim_ids") or "").split(";") if c]
        found = [f for f in found if f]
        best = max(found, key=lambda x: RANK.get(x, -1)) if found else None
        row["claim_db_status"] = best
        row["built_on_confirmed_claim"] = None if best is None else float(best == "confirmed")


def attach_human(rows: List[Dict[str, Any]], rating_files: List[str]) -> None:
    from collections import defaultdict
    from onkoloop.human_validation import HUMAN_RATING_METRICS
    scores: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for f in rating_files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                for metric in HUMAN_RATING_METRICS:
                    v = (r.get(metric) or "").strip()
                    if v:
                        scores[r["hypothesis_id"]][metric].append(float(v))
    for row in rows:
        s = scores.get(str(row["hypothesis_id"]))
        for metric in HUMAN_RATING_METRICS:
            vals = (s or {}).get(metric, [])
            row[f"expert_{metric}"] = round(sum(vals) / len(vals), 3) if vals else None
        row["expert_n_reviewers"] = len((s or {}).get("overall_priority", []))


def per_run_means(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    import pandas as pd
    if not rows:
        return []
    df = pd.DataFrame(rows)
    cols = [c for c in ["grounding", "bio_grounding", "testability", "controls", "distinction", "overall_score",
                        "comparison_gate_passed", "built_on_confirmed_claim", "expert_overall_priority"] if c in df]
    out = df.groupby(["paper", "model", "label", "group", "rep"], dropna=False)[cols].mean(numeric_only=True)
    out["n_hypotheses"] = df.groupby(["paper", "model", "label", "group", "rep"], dropna=False).size()
    return out.reset_index().to_dict("records")


def benchmark_tables(results: Path, out: Path) -> None:
    reg = {}
    try:
        reg = {k: m for k, m in common.load_registry().items()}
    except Exception:
        pass

    def meta(key):
        m = reg.get(key)
        return {"label": m.label if m else key, "group": m.group if m else ""}

    def is_ok(mpath: Path) -> bool:
        rec_path = mpath.parent / "run_record.json"
        if not rec_path.is_file():
            return True
        status = _json(rec_path).get("status")
        if status != "ok":
            print(f"  skip {mpath.parent.relative_to(results)}: status={status}")
            return False
        return True

    sci, conf = [], {}
    for mpath in sorted((results / "scifact").glob("*/metrics.json")):
        if not is_ok(mpath):
            continue
        key, met = mpath.parent.name, _json(mpath)
        if not met:
            continue
        row = {"model": key, **meta(key), "macro_f1": met["macro_f1"], "accuracy": met["accuracy"],
               "n_pairs": met["n_pairs"], "n_errors": met["n_errors"], "rationale_f1": met["rationale"]["f1"]}
        for lab, v in met["per_class"].items():
            for k in ("precision", "recall", "f1"):
                row[f"{lab}_{k}"] = v[k]
        sci.append(row); conf[key] = met["confusion_matrix"]
    common.append_csv(out / "scifact.csv", sci)
    common.write_json(out / "scifact_confusion.json", conf)

    pb, pbt = [], []
    for mpath in sorted((results / "pbench").glob("*/metrics.json")):
        if not is_ok(mpath):
            continue
        key, met = mpath.parent.name, _json(mpath)
        if not met.get("results"):
            continue
        for r in met["results"]:
            pbt.append({"model": key, **meta(key), **{k: v for k, v in r.items() if k != "code"}})
        def summar(rows, scope):
            done = [r for r in rows if not r.get("error")]
            return {"model": key, **meta(key), "scope": scope, "n_tasks": len(rows), "n_completed": len(done),
                    "decision_accuracy": round(sum(r["decision_correct"] for r in done) / len(done), 4) if done else None,
                    "accuracy_all_tasks": round(sum(bool(r["decision_correct"]) for r in rows) / len(rows), 4) if rows else None,
                    "mean_abs_p_error": round(sum(r["absolute_p_value_error"] for r in done) / len(done), 4) if done else None}
        res = met["results"]
        pb.append(summar(res, "all"))
        pb.append(summar([r for r in res if r["source_domain"] == "biodsa"], "biodsa"))
        pb.append(summar([r for r in res if r["source_domain"] != "biodsa"], "other_sources"))
        for diff in ("Easy", "Hard"):
            pb.append(summar([r for r in res if r["difficulty"] == diff], f"difficulty:{diff}"))
    common.append_csv(out / "pbench.csv", [r for r in pb if r["n_tasks"]])
    common.append_csv(out / "pbench_tasks.csv", pbt)

    bio = []
    for mpath in sorted((results / "biomnibench").glob("*/metrics.json")):
        if not is_ok(mpath):
            continue
        key, met = mpath.parent.name, _json(mpath)
        if met:
            bio.append({"model": key, **meta(key), "mean_score": met.get("mean_score"),
                        "ci_low": (met.get("ci95") or [None, None])[0], "ci_high": (met.get("ci95") or [None, None])[1],
                        "n_scored": met.get("n_scored"), "n_tasks": met.get("n_tasks"), "judge": met.get("judge")})
    common.append_csv(out / "biomni.csv", bio)

    dsa = []
    for mpath in sorted((results / "biodsa1k").glob("*/metrics.json")):
        if not is_ok(mpath):
            continue
        key, met = mpath.parent.name, _json(mpath)
        if met.get("n_tasks"):
            dsa.append({"model": key, **meta(key), **{k: met.get(k) for k in (
                "n_tasks", "n_no_decision", "accuracy", "macro_f1", "type_i_error", "type_ii_error")}})
    common.append_csv(out / "biodsa1k.csv", dsa)


def cmd_tables(args) -> int:
    results = common.results_root(args.results)
    out = Path(args.out) if args.out else results.parent / "tables"
    out.mkdir(parents=True, exist_ok=True)
    runs = run_rows(results)
    common.append_csv(out / "runs.csv", runs)
    common.append_csv(out / "stages.csv", stage_rows(results))
    hyps = hypothesis_rows(results)
    attach_validation(hyps, out / "claim_validation.csv")
    if args.human:
        attach_human(hyps, args.human)
    common.append_csv(out / "hypotheses.csv", hyps)
    common.append_csv(out / "hypothesis_runs.csv", per_run_means(hyps))
    benchmark_tables(results, out)
    failed = [r for r in runs if r["status"] not in ("ok",)]
    print(f"Tables in {out}: {len(runs)} run cells ({len(failed)} not ok), {len(hyps)} hypotheses")
    for r in failed[:20]:
        print(f"  {r['status']:13s} {r['task']:10s} {r['model']:18s} {r['paper']} {r['rep']} {r['error'][:120]}")
    return 0


def cmd_review(args) -> int:
    from onkoloop.human_validation import create_human_review_template
    results = common.results_root(args.results)
    out = Path(args.out) if args.out else results.parent / "human_review"
    rows = [r for r in hypothesis_rows(results) if str(r["rep"]) == "1" and r["rank"] <= args.top]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    for paper in sorted({r["paper"] for r in rows}):
        subset = [r for r in rows if r["paper"] == paper]
        info = create_human_review_template([{"id": r["hypothesis_id"], "statement": r["statement"]} for r in subset],
                                            out / paper)
        common.append_csv(out / paper / "review_key.csv",
                          [{"hypothesis_id": r["hypothesis_id"], "model": r["model"], "rank": r["rank"]} for r in subset])
        print(f"{paper}: {info['hypothesis_count']} blinded hypotheses -> {out / paper}")
    print("Share hypothesis_ratings.csv / pairwise_comparisons.csv only; keep review_key.csv private.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables"); t.add_argument("--results"); t.add_argument("--out")
    t.add_argument("--human", action="append", help="completed hypothesis_ratings.csv (repeatable)")
    t.set_defaults(func=cmd_tables)
    r = sub.add_parser("review-sheets"); r.add_argument("--results"); r.add_argument("--out")
    r.add_argument("--top", type=int, default=3); r.add_argument("--seed", type=int, default=2026)
    r.set_defaults(func=cmd_review)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
