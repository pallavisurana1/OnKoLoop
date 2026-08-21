"""The closed loop for the paper+data path: evidence-driven refinement and verdict write-back.

`feedback.run_feedback_loop` (Architecture B) closes the loop for the labelled-variant
vertical, but the paper+data path has no answer key and no blind_score — its evidence is the
executed verdict itself (the DE result, the predicted-vs-observed direction check, the judge's
rationale). This module closes THAT loop:

  generate -> execute -> verdict -> REFINE the refuted/ambiguous survivors with the actual
  evidence in the prompt -> RE-EXECUTE the revisions through the same process_one spine ->
  record lineage (parent_id / iteration) -> write every verdict back onto the hypotheses.

Cost discipline: the loop is OPT-IN (BIOEXEC_REFINE_ROUNDS=0 by default — a corpus batch on
small local models must not silently double its LLM bill), bounded per round
(BIOEXEC_REFINE_MAX, default 3), and a revision is only attempted when there is refinable
evidence: a refuted verdict, or an uncertain one whose direction check actually engaged.
A hypothesis the data never touched has nothing to learn from.

Write-back (`write_back_verdicts`) runs regardless of refinement: hypotheses.json stays the
immutable generator artifact, and hypotheses_with_verdicts.json is the joined record — the
file a future run (or a scientist) reads to know what was already tested, supported, refuted.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

REFINE_ROUNDS_ENV = "BIOEXEC_REFINE_ROUNDS"
REFINE_MAX_ENV = "BIOEXEC_REFINE_MAX"

# Statuses whose evidence can teach a revision something. `uncertain` qualifies only when the
# direction check engaged (mixed/inconclusive/refuted) — an uncertain verdict born of missing
# data would just regenerate the same untestable idea.
_REFINABLE_DIRECT = {"refuted"}
_REFINABLE_UNCERTAIN_CHECKS = {"mixed", "inconclusive", "refuted"}

_REFINE_PROMPT = """You are refining a scientific hypothesis AFTER its computational test ran. \
The analysis below is real (validated differential-expression executor on the user's dataset); \
reason ONLY from it.

ORIGINAL HYPOTHESIS
statement: {statement}
alternative: {alternative}
mechanism: {mechanism}
discriminating_prediction: {discriminating_prediction}
decisive_test: {decisive_test}
predictions: {predictions}

EXECUTED VERDICT
status: {status}
judge rationale: {rationale}

PREDICTED VS OBSERVED (deterministic check of the hypothesis's own genes/directions against \
the DE table):
{direction_check}

DE RESULT SUMMARY:
{de_summary}

Revise the hypothesis so it is CONSISTENT with these observations while remaining novel, \
mechanistic, and falsifiable ON THIS SAME DATASET. The revision must make at least one NEW \
discriminating prediction that this dataset (expression matrix + sample metadata) can decide — \
name concrete genes and expected directions. Do NOT merely negate the original or restate the \
observed result as a "prediction"; a revision must risk something the data has not already \
settled. If the evidence decisively refutes the idea and no honest data-consistent revision \
exists, say so.

Return ONLY JSON (no prose around it):
{{"action": "revise" | "drop",
  "reason": "one sentence (required for drop)",
  "statement": "revised hypothesis statement",
  "alternative": "what a negative result would mean",
  "mechanism": "revised mechanism",
  "discriminating_prediction": "the observation that favours the revision over its alternative",
  "decisive_test": "the analysis on THIS dataset that settles it (>= 10 words, name the comparison)",
  "predictions": ["testable predictions"]}}
"""


def refine_rounds() -> int:
    try:
        return max(0, int(os.environ.get(REFINE_ROUNDS_ENV, "0")))
    except ValueError:
        return 0


def refine_max() -> int:
    try:
        return max(1, int(os.environ.get(REFINE_MAX_ENV, "3")))
    except ValueError:
        return 3


def _parse_json(raw: str) -> dict:
    try:
        from onko_loop.llm import extract_json
        obj = extract_json(raw)
    except Exception:
        try:
            obj = json.loads(raw)
        except Exception:
            return {}
    return obj if isinstance(obj, dict) else {}


def is_refinable(result: dict) -> bool:
    status = str(result.get("status", "")).lower()
    if status in _REFINABLE_DIRECT:
        return True
    if status == "uncertain":
        check = result.get("direction_check") or {}
        return str(check.get("verdict", "")).lower() in _REFINABLE_UNCERTAIN_CHECKS
    return False


def _de_summary(result: dict) -> str:
    stats = ((result.get("analysis_result") or {}).get("statistics")) or {}
    lines = [f"genes_tested={stats.get('genes_tested')}, "
             f"fdr_significant={stats.get('fdr_significant')} at "
             f"FDR<={stats.get('fdr_threshold')}"]
    for key, label in (("top_upregulated", "top upregulated"),
                       ("top_downregulated", "top downregulated")):
        rows = stats.get(key) or []
        rendered = ", ".join(f"{r.get('gene')}(log2fc={r.get('log2fc')}, padj={r.get('padj')})"
                             for r in rows[:8] if isinstance(r, dict))
        if rendered:
            lines.append(f"{label}: {rendered}")
    return "\n".join(lines) or "(no summary statistics available)"


def build_revision(hyp: dict, result: dict, llm_fn: Callable[[str], str],
                   *, iteration: int) -> tuple[Optional[dict], str]:
    """One refine call. Returns (revised_hyp | None, reason). Never raises."""
    check = result.get("direction_check") or {}
    prompt = _REFINE_PROMPT.format(
        statement=str(hyp.get("statement", ""))[:600],
        alternative=str(hyp.get("alternative", "") or "(none stated)")[:400],
        mechanism=str(hyp.get("mechanism", "") or "(none stated)")[:500],
        discriminating_prediction=str(hyp.get("discriminating_prediction", "") or "(none)")[:400],
        decisive_test=str(hyp.get("decisive_test", "") or "(none)")[:400],
        predictions="; ".join(str(p) for p in (hyp.get("predictions") or [])[:5]) or "(none)",
        status=str(result.get("status", "")),
        rationale=str(result.get("rationale", ""))[:600],
        direction_check=json.dumps({k: check.get(k) for k in
                                    ("verdict", "decisive", "n_match", "n_contradict",
                                     "n_significant", "n_measured", "per_gene", "contrast")},
                                   indent=2, default=str)[:2500],
        de_summary=_de_summary(result)[:2000],
    )
    try:
        obj = _parse_json(llm_fn(prompt) or "")
    except Exception as exc:
        return None, f"refine LLM call failed: {type(exc).__name__}: {exc}"
    if not obj:
        return None, "refine reply was not parseable JSON"
    if str(obj.get("action", "")).lower() == "drop":
        return None, f"model dropped the hypothesis: {str(obj.get('reason', ''))[:200]}"
    statement = str(obj.get("statement", "")).strip()
    disc = str(obj.get("discriminating_prediction", "")).strip()
    test = str(obj.get("decisive_test", "")).strip()
    # Mirror the generator's own falsifiability gate: a revision without a discriminating
    # prediction and a substantive decisive test is not a hypothesis, it is prose.
    if not statement or statement == str(hyp.get("statement", "")).strip():
        return None, "revision did not change the statement"
    if not disc or len(test.split()) < 10:
        return None, "revision lacks a discriminating_prediction or a substantive decisive_test"
    revised = dict(hyp)
    revised.update({
        "id": str(uuid.uuid4()),
        "parent_id": str(hyp.get("id", "")),
        "iteration": int(hyp.get("iteration") or 0) + 1,
        "agent": f"{hyp.get('agent', 'unknown')}+refiner",
        "statement": statement,
        "alternative": str(obj.get("alternative", hyp.get("alternative", "")))[:600],
        "mechanism": str(obj.get("mechanism", hyp.get("mechanism", "")))[:1200],
        "discriminating_prediction": disc[:600],
        "decisive_test": test[:600],
        "predictions": [str(p) for p in (obj.get("predictions") or [])][:6]
                       or list(hyp.get("predictions") or []),
        "refinement_of_status": str(result.get("status", "")),
        "refinement_reason": str(obj.get("reason", ""))[:300],
        # The revision has NOT been critiqued/grounded; its inherited scores are the parent's.
        # Mark that explicitly so no reader mistakes them for scores of the revised text.
        "scores_inherited_from_parent": True,
    })
    _ = iteration  # reserved for multi-round bookkeeping in the trace
    return revised, "revised"


def run_refinement(hyps: list[dict], results: list[dict], *,
                   llm_fn: Optional[Callable[[str], str]],
                   process_fn: Callable[[dict, int, int], dict],
                   trace: Callable[[str], Any],
                   rounds: Optional[int] = None,
                   max_per_round: Optional[int] = None) -> list[dict]:
    """Refine-and-re-execute loop over executed results. Returns results incl. revisions.

    `process_fn(hyp, idx, total)` must run the full per-hypothesis spine (process_one) —
    the revision faces the same requirements/provisioning/execution/verdict discipline as
    any first-generation hypothesis. No shortcut path exists on purpose.
    """
    rounds = refine_rounds() if rounds is None else rounds
    max_per_round = refine_max() if max_per_round is None else max_per_round
    if rounds <= 0:
        return results
    if llm_fn is None:
        trace("  [REFINE] skipped: no model backend (refinement needs an LLM)")
        return results

    # process_one truncates result ids to 8 chars (result["id"] = hyp["id"][:8]) while the
    # generator carries full UUIDs — the same convention onko_report._result_for handles.
    # Matching must be prefix-tolerant in BOTH directions or the loop silently refines nothing.
    by_id = {str(h.get("id", "")): h for h in hyps}

    def _find_parent(rid: str) -> Optional[dict]:
        if not rid:
            return None
        if rid in by_id:
            return by_id[rid]
        return next((h for k, h in by_id.items()
                     if k.startswith(rid) or rid.startswith(k)), None)

    all_results = list(results)
    frontier = list(results)
    counter = len(results)
    for rnd in range(1, rounds + 1):
        candidates = [r for r in frontier if is_refinable(r)][:max_per_round]
        trace("")
        trace(f"  -- REFINEMENT ROUND {rnd}/{rounds}: {len(candidates)} refinable "
              f"result(s) (cap {max_per_round}) " + "-" * 10)
        if not candidates:
            trace("  [REFINE] nothing refinable — every verdict is either supported or "
                  "carries no engageable evidence")
            break
        new_frontier: list[dict] = []
        for res in candidates:
            parent = _find_parent(str(res.get("id", "")))
            if parent is None:
                trace(f"  [REFINE] {str(res.get('id', ''))[:8]}: no matching hypothesis "
                      "object; skipped")
                continue
            revised, why = build_revision(parent, res, llm_fn, iteration=rnd)
            if revised is None:
                trace(f"  [REFINE] {str(res.get('id', ''))[:8]}: {why}")
                continue
            trace(f"  [REFINE] {str(res.get('id', ''))[:8]} -> revision "
                  f"{revised['id'][:8]} (iteration {revised['iteration']})")
            trace(f"           {revised['statement'][:180]}")
            by_id[revised["id"]] = revised
            counter += 1
            try:
                new_res = process_fn(revised, counter, counter)
            except Exception as exc:
                trace(f"  [REFINE] re-execution failed: {type(exc).__name__}: {exc}")
                continue
            new_res["refined_from"] = str(res.get("id", ""))
            new_res["iteration"] = revised["iteration"]
            all_results.append(new_res)
            new_frontier.append(new_res)
        frontier = new_frontier
        if not frontier:
            break
    return all_results


def _compact_check(check: Any) -> Any:
    if not isinstance(check, dict):
        return check
    return {k: check.get(k) for k in ("verdict", "decisive", "n_match", "n_contradict",
                                      "n_significant", "n_measured", "n_expected", "source")}


def write_back_verdicts(generator_json: str | Path, results: list[dict],
                        out_path: Optional[str | Path] = None) -> Optional[Path]:
    """Join executed verdicts back onto the generator's hypotheses and persist the record.

    Previously verdicts lived only in a parallel results.json joined at render time; re-running
    the generator on the same paper could not know a hypothesis was already refuted. This file
    is the durable answer. hypotheses.json itself is never mutated (immutable artifact).
    """
    src = Path(generator_json)
    if not src.exists():
        return None
    data = json.loads(src.read_text())
    hyps = data.get("hypotheses") if isinstance(data, dict) else data
    if not isinstance(hyps, list):
        return None

    by_id: dict[str, dict] = {}
    for r in results:
        rid = str(r.get("id", ""))
        if rid:
            by_id[rid] = r
    def find(hid: str) -> Optional[dict]:
        if hid in by_id:
            return by_id[hid]
        return next((r for k, r in by_id.items()
                     if k and hid and (k.startswith(hid) or hid.startswith(k))), None)

    n_tested = 0
    for h in hyps:
        if not isinstance(h, dict):
            continue
        r = find(str(h.get("id", "")))
        if r is None:
            h["verdict"] = ""
            h["tested"] = False
            continue
        n_tested += 1
        h["tested"] = True
        h["verdict"] = str(r.get("status", ""))
        h["verdict_judge"] = str(r.get("judge", "") or "")
        h["verdict_rationale"] = str(r.get("rationale", ""))[:500]
        h["direction_check"] = _compact_check(r.get("direction_check"))

    refined = [r for r in results if r.get("refined_from")]
    payload = {
        "source": str(src),
        "n_hypotheses": len(hyps),
        "n_tested": n_tested,
        "verdict_counts": _counts(h.get("verdict", "") for h in hyps if isinstance(h, dict)),
        "hypotheses": hyps,
        "refined_results": [{k: r.get(k) for k in
                             ("id", "refined_from", "iteration", "statement", "status",
                              "judge", "rationale")} | {"direction_check":
                                                        _compact_check(r.get("direction_check"))}
                            for r in refined],
        "note": ("verdicts are executed-data verdicts joined from results.json; "
                 "hypotheses.json is never mutated"),
    }
    out = Path(out_path) if out_path else src.with_name("hypotheses_with_verdicts.json")
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return out


def _counts(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        key = str(v or "untested")
        out[key] = out.get(key, 0) + 1
    return out


__all__ = ["run_refinement", "build_revision", "is_refinable", "write_back_verdicts",
           "refine_rounds", "refine_max", "REFINE_ROUNDS_ENV", "REFINE_MAX_ENV"]
