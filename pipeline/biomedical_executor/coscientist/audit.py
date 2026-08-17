"""The gold audit (Phase 3) — the TEST that certifies the blind loop, using ground truth.

The feedback loop (feedback.py) runs blind: it decides "better" from a label-free signal
because deployment has no answer key. This module asks the question that blind signal cannot
answer about itself: **did "better" actually mean closer to the truth?**

It re-runs the SAME held-out split the loop used, and for each refinement step compares what
the loop BELIEVED (blind_score went up) against what is TRUE (gold_score went up). It emits a
trust certificate: how often blind agreed with gold, and whether the loop's final hypothesis
actually beat the initial one on gold. If they diverge, the loop is a RED BUILD — its blind
signal is not trustworthy yet, so it must not ship for discovery (the doc's "don't build an
unmeasurable loop", made concrete).

Gold is used here and ONLY here — to test the loop, never to run it. Requires a Verifier that
`supports_gold_audit()` (the variant Verifier does, via ClinVar CLNSIG; most domains won't —
that's expected, and it just means the loop cannot be certified on that domain).

stdlib-only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .verifier import Verifier, split_data
from .feedback import FeedbackResult


@dataclass
class AuditStep:
    i: int
    blind_better: bool     # what the loop believed at this step
    gold_better: bool      # what is actually true (vs ground truth)
    agree: bool
    blind_score: float
    gold_score: float


@dataclass
class AuditResult:
    steps: list[AuditStep]
    trust: float                 # fraction of steps where blind agreed with gold
    initial_gold: float
    final_gold: float
    gold_gain: float             # final_gold - initial_gold on the loop's kept hypothesis
    verdict: str                 # TRUSTWORTHY | UNTRUSTWORTHY | INCONCLUSIVE
    detail: dict = field(default_factory=dict)


def audit_feedback(result: FeedbackResult, data: list, verifier: Verifier, *,
                   trust_threshold: float = 0.5) -> AuditResult:
    """Certify a completed feedback run against ground truth on the SAME held-out split.

    trust = (#steps where blind_better == gold_better) / (#steps). The verdict couples that
    with whether the loop's FINAL kept hypothesis actually improved gold over the initial:
      TRUSTWORTHY   — blind tracked gold (trust >= threshold) AND final gold gain >= 0
      UNTRUSTWORTHY — blind and gold diverged (the loop fooled itself)
      INCONCLUSIVE  — no refinement steps to judge (loop kept the initial hypothesis)
    """
    if not verifier.supports_gold_audit():
        raise ValueError(f"{type(verifier).__name__} has no gold audit hook — cannot certify")

    _dev, held = split_data(data, result.held_out_frac, result.seed)  # SAME split as the loop

    chain = result.chain
    steps: list[AuditStep] = []
    prev_gold = verifier.gold_score(chain[0].hyp, held).score
    prev_blind = chain[0].blind_score
    for it in chain[1:]:
        gold = verifier.gold_score(it.hyp, held).score
        blind_better = it.blind_score > prev_blind
        gold_better = gold > prev_gold
        steps.append(AuditStep(it.i, blind_better, gold_better, blind_better == gold_better,
                               it.blind_score, gold))
        prev_gold, prev_blind = gold, it.blind_score

    initial_gold = verifier.gold_score(chain[0].hyp, held).score
    final_gold = verifier.gold_score(result.best_hyp, held).score
    gold_gain = round(final_gold - initial_gold, 4)
    trust = round(sum(s.agree for s in steps) / len(steps), 4) if steps else 0.0

    if not steps:
        verdict = "INCONCLUSIVE"
    elif trust >= trust_threshold and gold_gain >= 0:
        verdict = "TRUSTWORTHY"
    else:
        verdict = "UNTRUSTWORTHY"

    return AuditResult(steps, trust, round(initial_gold, 4), round(final_gold, 4),
                       gold_gain, verdict,
                       {"n_steps": len(steps), "trust_threshold": trust_threshold})


def format_certificate(result: FeedbackResult, audit: AuditResult, *, domain: str = "") -> str:
    """Plain-text trust certificate (the Phase-3 deliverable)."""
    L = ["=" * 68, f"GOLD AUDIT — trust certificate for the blind feedback loop"
         + (f"  [{domain}]" if domain else ""), "=" * 68,
         f"held-out fraction : {result.held_out_frac}    seed: {result.seed}",
         f"iterations kept   : {result.n_kept}    stop: {result.stop_reason}", ""]
    L.append("PER-STEP  (did the loop's blind 'better' match the truth?)")
    L.append(f"  {'step':>4}  {'blind↑':>6}  {'gold↑':>6}  {'agree':>6}  {'blind':>7}  {'gold':>7}")
    for s in audit.steps:
        L.append(f"  {s.i:>4}  {str(s.blind_better):>6}  {str(s.gold_better):>6}  "
                 f"{('✓' if s.agree else '✗'):>6}  {s.blind_score:>7.3f}  {s.gold_score:>7.3f}")
    L += ["",
          f"TRUST (blind agrees with gold) : {audit.trust:.2f}",
          f"GOLD initial → final           : {audit.initial_gold:.3f} → {audit.final_gold:.3f}  "
          f"(gain {audit.gold_gain:+.3f})",
          f"VERDICT                        : {audit.verdict}", ""]
    if audit.verdict == "UNTRUSTWORTHY":
        L.append("→ RED BUILD: the blind signal did not track truth on this domain. The loop "
                 "improved its own score while gold said otherwise — do NOT trust it for "
                 "discovery until the blind signal is fixed.")
    elif audit.verdict == "TRUSTWORTHY":
        L.append("→ the blind 'better' signal tracked ground truth here, which is what licenses "
                 "running the loop where there is no gold.")
    else:
        L.append("→ the loop kept the initial hypothesis (no refinement improved held-out "
                 "blind_score); nothing to certify.")
    L.append("=" * 68)
    return "\n".join(L)


__all__ = ["AuditStep", "AuditResult", "audit_feedback", "format_certificate"]
