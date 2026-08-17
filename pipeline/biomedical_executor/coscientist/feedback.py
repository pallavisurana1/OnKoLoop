"""The Phase-3 feedback loop (Architecture B) — general, BLIND, domain-agnostic.

This is the self-improving co-scientist step Pallavi's generator lacks: Evidence flows back
into a refine step, the refined hypothesis is re-tested, and it is kept only if it is better.
The loop talks ONLY to a Verifier (verifier.py) and NEVER sees ground truth — because the real
deployment case (a novel cohort, a novel claim) has no answer key. "Better" is the Verifier's
label-free blind_score, decided on a HELD-OUT split so a refinement that merely fit the dev
data is rejected (the p-hacking guard).

Whether that blind signal actually tracks truth is a SEPARATE question, answered offline by
audit.py using gold — never here. Gold tests the loop; it does not run it.

Each kept version is persisted as an episode linked to its parent (EpisodicStore, Phase 2.1,
`parent_hypothesis_id`) so a hypothesis can be followed across refinement iterations.

stdlib-only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .verifier import Verifier, split_data


@dataclass
class Iteration:
    i: int
    hyp: dict
    blind_score: float
    kept: bool
    parent_id: str
    detail: dict = field(default_factory=dict)


@dataclass
class FeedbackResult:
    chain: list[Iteration]           # every version tried, in order (kept flag on each)
    best_hyp: dict                   # the final kept hypothesis
    best_blind: float                # its held-out blind score
    n_kept: int                      # improvements accepted (0 = initial was best)
    stop_reason: str
    held_out_frac: float
    seed: int

    def kept_chain(self) -> list[Iteration]:
        return [it for it in self.chain if it.kept]


def _hid(hyp: dict, i: int) -> str:
    return str(hyp.get("id") or hyp.get("hypothesis_id") or f"iter{i}")


def run_feedback_loop(
    hyp: dict,
    data: list,
    verifier: Verifier,
    *,
    max_iters: int = 5,
    held_out_frac: float = 0.5,
    seed: int = 0,
    min_improvement: float = 1e-9,
    llm_fn: Optional[Callable] = None,
    store=None,
) -> FeedbackResult:
    """Greedily refine a hypothesis, keeping a version only if held-out blind_score improves.

    Decision signal = `verifier.blind_score` on the HELD-OUT split (label-free). The refiner
    (`verifier.refine`) sees only the DEV split. Stops on: no refinement offered, no held-out
    improvement, or max_iters. Records each kept version to `store` (EpisodicStore) linked to
    its parent.
    """
    dev, held = split_data(data, held_out_frac, seed)

    current = hyp
    best = verifier.blind_score(current, held).score
    parent_id = _hid(current, 0)
    chain = [Iteration(0, current, best, True, parent_id, {"role": "initial"})]
    n_kept, stop_reason = 0, "reached max_iters"

    for i in range(1, max_iters + 1):
        refined = verifier.refine(current, dev, llm_fn)
        if not refined:
            stop_reason = "no further refinement offered"
            break
        s = verifier.blind_score(refined, held).score
        kept = s > best + min_improvement
        rid = _hid(refined, i)
        chain.append(Iteration(i, refined, s, kept, parent_id, {"role": "refinement"}))

        if store is not None:
            _record(store, refined, parent_id=parent_id, iteration=i,
                    blind_score=s, kept=kept, domain=verifier.domain)

        if not kept:
            stop_reason = "held-out blind_score did not improve (stop = N+1 !> N)"
            break
        current, best, parent_id, n_kept = refined, s, rid, n_kept + 1

    return FeedbackResult(chain, current, best, n_kept, stop_reason, held_out_frac, seed)


def _record(store, hyp: dict, *, parent_id: str, iteration: int, blind_score: float,
            kept: bool, domain: str) -> None:
    """Persist a refined version as an episode (reuses EpisodicStore via a light Evidence-shape).

    We import Evidence lazily so this module stays usable without the bridge's soft deps."""
    from .bridge import Evidence
    ev = Evidence(
        hypothesis_id=_hid(hyp, iteration), agent="evolution", domain=domain,
        statement=str(hyp.get("statement", "")), overall_score=float(blind_score),
        testable=True, matched_signals=[], gate_reason="",
        status="kept" if kept else "rejected",
        metrics={"blind_score": blind_score, "iteration": iteration, "kept": kept,
                 "claim": hyp.get("claim", {})},
        summary=f"iter {iteration}: blind_score={blind_score} ({'kept' if kept else 'rejected'})",
    )
    store.record(ev, iteration=iteration, parent_hypothesis_id=parent_id)


__all__ = ["Iteration", "FeedbackResult", "run_feedback_loop"]
