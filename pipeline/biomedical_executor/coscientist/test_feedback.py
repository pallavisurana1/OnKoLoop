"""Contract for the Phase-3 feedback loop + gold audit — proven on a CONTROLLABLE toy verifier
so the general machinery is tested without depending on n=10 variant noise.

The load-bearing pair:
  * ToyVerifier(proxy_aligned=True)  — blind signal tracks truth → audit must certify TRUSTWORTHY
  * ToyVerifier(proxy_aligned=False) — blind signal ANTI-tracks truth → the loop "improves" its
    own score while gold gets worse; the audit MUST catch it (UNTRUSTWORTHY). That caught
    divergence is the whole reason the audit exists.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_feedback
"""
from __future__ import annotations

import os
import sys
import tempfile

from .verifier import Verifier, ToyVerifier, ScoreResult, split_data
from .bridge import GateResult
from .feedback import run_feedback_loop
from .audit import audit_feedback, format_certificate
from .memory import EpisodicStore


def _toy_data(t_star: int = 5, span: int = 10, repeat: int = 6) -> list[dict]:
    """Dense, boundary-balanced data: every x in [0,span) repeated `repeat` times, so ANY
    50/50 split contains points on both sides of t*=5. This removes the degeneracy where a
    sparse split lands all positives in one half (making the initial threshold already optimal).
    With t=2 initial, the aligned optimum is t*=5 (a strict improvement on held-out)."""
    return [{"x": x, "y": 1 if x >= t_star else 0} for x in range(span) for _ in range(repeat)]


class _NoGold(Verifier):
    domain = "no-gold"
    def can_test(self, h): return GateResult(True, [], "")
    def blind_score(self, h, d): return ScoreResult(0.0)
    def refine(self, h, d, llm_fn=None): return None


def _run() -> int:
    failures = 0

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    data = _toy_data()

    # ── split determinism (audit must reuse the loop's held-out) ──
    print("== held-out split ==")
    check("same seed -> same split", split_data(data, 0.5, 3) == split_data(data, 0.5, 3))
    check("different seed -> different split", split_data(data, 0.5, 3) != split_data(data, 0.5, 4))

    # ── honest signal: blind tracks gold -> loop improves truth, audit certifies ──
    print("\n== aligned verifier (blind tracks truth) ==")
    va = ToyVerifier(proxy_aligned=True)
    r = run_feedback_loop({"t": 2, "id": "h0"}, data, va, max_iters=8, held_out_frac=0.5, seed=1)
    check("loop accepted >=1 refinement", r.n_kept >= 1)
    check("loop moved the threshold UP toward the truth (t*=5)", r.best_hyp["t"] > 2)
    check("loop terminates with a stop reason", bool(r.stop_reason))
    a = audit_feedback(r, data, va)
    check("audit verdict TRUSTWORTHY", a.verdict == "TRUSTWORTHY")
    check("  blind agreed with gold (trust >= 0.5)", a.trust >= 0.5)
    check("  gold actually improved (gain > 0)", a.gold_gain > 0)
    check("certificate renders with a VERDICT line", "VERDICT" in format_certificate(r, a, domain="toy"))

    # ── THE catch: anti-correlated proxy -> loop fools itself, audit flags it ──
    print("\n== diverged verifier (blind ANTI-tracks truth) ==")
    vd = ToyVerifier(proxy_aligned=False)
    r2 = run_feedback_loop({"t": 2, "id": "h0"}, data, vd, max_iters=8, held_out_frac=0.5, seed=1)
    check("loop still 'improved' its blind score (>=1 kept)", r2.n_kept >= 1)
    # anti-proxy optimum is a DEGENERATE extreme (all-pos t<=1 or all-neg t>=9), away from t*=5
    check("loop moved AWAY from the truth (degenerate extreme, |t-5|>=4)",
          abs(r2.best_hyp["t"] - 5) >= 4)
    a2 = audit_feedback(r2, data, vd)
    check("audit verdict UNTRUSTWORTHY (divergence caught)", a2.verdict == "UNTRUSTWORTHY")
    check("  gold did NOT improve (gain <= 0)", a2.gold_gain <= 0)
    check("  certificate flags RED BUILD", "RED BUILD" in format_certificate(r2, a2))

    # ── memory: refinement chain persists, linked to parent ──
    print("\n== episodic memory (refinement chain) ==")
    store = EpisodicStore(os.path.join(tempfile.mkdtemp(), "fb.sqlite"))
    r3 = run_feedback_loop({"t": 2, "id": "h0"}, data, va, max_iters=8, seed=1, store=store)
    eps = store.all_episodes()
    check("one episode per refinement version tried", len(eps) == len(r3.chain) - 1)
    check("every episode links to a parent hypothesis", all(e["parent_hypothesis_id"] for e in eps))
    check("episodes carry the blind_score metric", all("blind_score" in e["metrics"] for e in eps))

    # ── audit requires a gold hook ──
    print("\n== gold hook required for audit ==")
    raised = False
    try:
        audit_feedback(r, data, _NoGold())
    except ValueError:
        raised = True
    check("auditing a non-auditable verifier raises", raised)
    check("ToyVerifier advertises the gold hook", va.supports_gold_audit())
    check("_NoGold does not", not _NoGold().supports_gold_audit())

    total = 20
    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
