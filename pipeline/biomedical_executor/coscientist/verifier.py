"""The Verifier socket (Phase 3) — the ONLY domain-specific part of the feedback loop.

The Phase-3 feedback loop (feedback.py) is general: generate → test → refine → re-test →
keep-if-better → memory. It never mentions variants. Everything domain-specific plugs in here,
behind one small interface, so a second domain is a second Verifier, not a rewrite (P2:
breadth by adoption, verified-depth by gating; the variant slice is the proving ground, not
the product).

A Verifier answers three questions the loop needs:
  can_test(hyp)          — is this a claim this domain can evaluate at all? (the gate)
  blind_score(hyp, data) — a LABEL-FREE "better" signal (deployment has no answer key)
  refine(hyp, dev, llm)  — the Evolution step: propose a sharper hypothesis from dev evidence

A Verifier MAY also expose a gold audit hook:
  gold_score(hyp, data)  — accuracy vs GROUND TRUTH. Used ONLY by the offline audit
                            (audit.py) to certify that blind_score tracks truth; NEVER by
                            the loop. Most domains won't have it — that's the normal case.

stdlib-only. `ToyVerifier` here is a controllable reference used by the tests so the general
machinery can be proven without depending on n=10 variant noise.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .bridge import GateResult


@dataclass
class ScoreResult:
    """A verifier's judgement of one hypothesis on one set of data."""
    score: float
    detail: dict = field(default_factory=dict)


class Verifier:
    """Domain socket. Subclass and implement the three loop methods (+ optional gold hook)."""

    domain: str = "abstract"

    def can_test(self, hyp: dict) -> GateResult:
        raise NotImplementedError

    def blind_score(self, hyp: dict, data: Any) -> ScoreResult:
        """Label-free 'better' signal on a data subset. Higher = better. No ground truth."""
        raise NotImplementedError

    def refine(self, hyp: dict, dev_data: Any, llm_fn: Optional[Callable] = None) -> Optional[dict]:
        """Propose a sharper hypothesis from the DEV split; return None when it can't improve."""
        raise NotImplementedError

    # ── optional gold audit hook (offline validation only) ──
    def supports_gold_audit(self) -> bool:
        return False

    def gold_score(self, hyp: dict, data: Any) -> ScoreResult:
        """Accuracy vs GROUND TRUTH. Only auditable verifiers implement this."""
        raise NotImplementedError(f"{type(self).__name__} has no gold audit hook")


def split_data(data: list, held_out_frac: float, seed: int) -> tuple[list, list]:
    """Shuffle (seeded) and split into (dev, held_out). Same seed → same split (the audit
    must score on the SAME held-out variants the loop decided on). Held-out discipline mirrors
    the graduation gate."""
    if not 0.0 < held_out_frac < 1.0:
        raise ValueError("held_out_frac must be in (0,1)")
    items = list(data)
    random.Random(seed).shuffle(items)
    n_held = max(1, int(round(len(items) * held_out_frac)))
    held_out, dev = items[:n_held], items[n_held:]
    return dev, held_out


# ── ToyVerifier: a controllable reference for the tests ──────────────────────────
class ToyVerifier(Verifier):
    """A threshold classifier over items {"x": int, "y": 0|1}. The hypothesis is {"t": int};
    it predicts positive iff x >= t.

    `proxy_aligned` controls whether the LABEL-FREE signal tracks truth:
      True  — blind_score agrees with y  → hill-climbing blind ALSO improves gold (honest signal)
      False — blind_score agrees with (1 - y) → hill-climbing blind DEGRADES gold (a bad,
              anti-correlated proxy). The audit must catch this — that is its whole purpose.
    This lets the tests prove both a passing audit and a caught divergence, deterministically.
    """

    domain = "toy"

    def __init__(self, proxy_aligned: bool = True):
        self.proxy_aligned = proxy_aligned

    def can_test(self, hyp: dict) -> GateResult:
        return GateResult(True, [], "toy verifier: always testable")

    @staticmethod
    def _predict(hyp: dict, item: dict) -> int:
        return 1 if item["x"] >= hyp["t"] else 0

    def _proxy(self, item: dict) -> int:
        return item["y"] if self.proxy_aligned else 1 - item["y"]

    def blind_score(self, hyp: dict, data: list) -> ScoreResult:
        if not data:
            return ScoreResult(0.0, {"t": hyp["t"], "n": 0})
        acc = sum(self._predict(hyp, it) == self._proxy(it) for it in data) / len(data)
        return ScoreResult(round(acc, 4), {"t": hyp["t"], "n": len(data)})

    def gold_score(self, hyp: dict, data: list) -> ScoreResult:
        if not data:
            return ScoreResult(0.0, {"t": hyp["t"], "n": 0})
        acc = sum(self._predict(hyp, it) == it["y"] for it in data) / len(data)
        return ScoreResult(round(acc, 4), {"t": hyp["t"], "n": len(data)})

    def supports_gold_audit(self) -> bool:
        return True

    def refine(self, hyp: dict, dev_data: list, llm_fn=None) -> Optional[dict]:
        """Jump to the threshold that maximizes the (label-free) blind signal on DEV.

        Argmax rather than a ±1 hill-climb so the loop's decision is robust to the exact
        held-out split (a small ±1 step can tie on a thin split and flake). Returns None when
        the current threshold is already dev-optimal — that is the natural stop."""
        if not dev_data:
            return None
        cur = self.blind_score(hyp, dev_data).score
        xs = [it["x"] for it in dev_data]
        best_t, best_s = None, cur
        for t in range(min(xs), max(xs) + 2):
            s = self.blind_score({"t": t}, dev_data).score
            if s > best_s:
                best_t, best_s = t, s
        return {"t": best_t} if best_t is not None else None


__all__ = ["ScoreResult", "Verifier", "ToyVerifier", "split_data"]
