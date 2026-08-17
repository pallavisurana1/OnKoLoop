"""Intake router (Phase 4.1) — dispatch a request into one of three modes.

The product is NOT just the discovery loop. It spans three modes, and a simple question must
NOT pay for the full Planner→Coder→Executor→refine machinery (the "don't collapse the router
into the loop" rule; CoALA adaptive decision cycle; AISAC Router simple→Coordinator /
complex→Planner). This preserves the Biomni-like general assistant alongside the co-scientist.

  ASK      — biological Q&A. No code, no data run. A tool-informed answer. (ask.py)
  ANALYZE  — a one-shot data/code task: classify this VCF, compute this, parse that.
             The existing executor loop (loop/runner.py). Carries a DEPTH (shallow|full).
  DISCOVER — the hypothesis loop: generate/rank/gate/test/refine hypotheses.
             The bridge (Arch A) + feedback loop (Arch B).

Two levels of routing:
  (1) MODE   — Ask / Analyze / Discover.
  (2) DEPTH  — within Analyze, shallow (single step, skip the Planner) vs full (plan + retry).
               A trivial task shouldn't pay for planning; a multi-step one should.

Deterministic keyword classifier first (transparent, offline, house style — same as the
testability gate / verifier / graduation gate), with an LLM-classifier SEAM for fuzzy cases.
General and domain-agnostic: mode routing never mentions variants.

stdlib-only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class Mode(str, Enum):
    ASK = "ask"
    ANALYZE = "analyze"
    DISCOVER = "discover"


class Depth(str, Enum):
    SHALLOW = "shallow"     # single step, skip the Planner
    FULL = "full"           # plan + per-step retry


@dataclass
class RouteDecision:
    mode: Mode
    depth: Depth = Depth.FULL         # only meaningful for ANALYZE
    reason: str = ""
    signals: list[str] = field(default_factory=list)
    source: str = "deterministic"     # deterministic | llm | override

    def to_dict(self) -> dict:
        return {"mode": self.mode.value, "depth": self.depth.value,
                "reason": self.reason, "signals": self.signals, "source": self.source}


# ── signal vocabularies ──────────────────────────────────────────────────────────
# DISCOVER: hypothesis generation / testing / refinement (the co-scientist loop).
_DISCOVER = [
    "hypothesis", "hypotheses", "co-scientist", "coscientist", "self-improving",
    "generate hypotheses", "refine the", "refine this hypothesis", "which hypothesis",
    "rank the hypotheses", "evidence for the claim", "test the claim", "discover",
]
# ANALYZE: produce a result from data/code (a one-shot computation).
_ANALYZE = [
    "classify", "annotate", "parse", "compute", "calculate", "score the", "analyze",
    "process", "run the", "plot", "summarize the file", "count", "extract from",
    "tabulate", "filter the", "align", "quantify",
]
# ASK: seeking an explanation / fact (biological Q&A). Interrogative openers.
_ASK = [
    "what is", "what are", "what does", "why", "how does", "how do", "how is",
    "explain", "describe", "tell me about", "which gene", "is there", "does the",
    "what causes", "define", "list the known", "overview of",
]
# Multi-step signals -> ANALYZE depth = full (needs the Planner).
_MULTISTEP = [
    " and then ", " then ", "; ", " after that ", "step 1", "first,", "finally,",
    "for each", "compare", "and report", "and classify", "and summarize", "combine",
]


def _hits(hay: str, vocab: list[str]) -> list[str]:
    return [w for w in vocab if w in hay]


def classify_depth(request: str) -> Depth:
    """Shallow unless the task is clearly multi-step or long (then it needs the Planner)."""
    hay = f" {request.strip().lower()} "
    multi = _hits(hay, _MULTISTEP)
    if multi or len(request.split()) > 40:
        return Depth.FULL
    return Depth.SHALLOW


def route(request: str, *, has_data_file: bool = False, has_hypotheses: bool = False,
          llm_fn: Optional[Callable] = None) -> RouteDecision:
    """Classify a request into (mode, depth).

    Hard signals win first: an explicit hypotheses.json → DISCOVER; a data file with no
    discovery intent → ANALYZE. Otherwise a deterministic keyword vote, with an LLM tie-break
    seam. Default is ASK — a request with no compute/discovery signal must not pay for the loop.
    """
    hay = f" {request.strip().lower()} "

    # 1) hard structural signals
    if has_hypotheses:
        return RouteDecision(Mode.DISCOVER, reason="a hypotheses.json was supplied",
                             signals=["hypotheses_file"])

    d_hits = _hits(hay, _DISCOVER)
    a_hits = _hits(hay, _ANALYZE)
    k_hits = _hits(hay, _ASK)

    if has_data_file and not d_hits:
        depth = classify_depth(request)
        return RouteDecision(Mode.ANALYZE, depth,
                             reason=f"a data file was supplied (analyze, {depth.value})",
                             signals=["data_file"] + a_hits)

    # 2) deterministic keyword vote
    if d_hits and len(d_hits) >= len(a_hits):
        return RouteDecision(Mode.DISCOVER, reason=f"discovery signals: {d_hits}", signals=d_hits)
    if a_hits and len(a_hits) > len(k_hits):
        depth = classify_depth(request)
        return RouteDecision(Mode.ANALYZE, depth,
                             reason=f"analysis signals: {a_hits} ({depth.value})", signals=a_hits)
    if k_hits:
        return RouteDecision(Mode.ASK, reason=f"question signals: {k_hits}", signals=k_hits)

    # 3) ambiguous — LLM tie-break if available, else default ASK (cheapest, don't pay the loop)
    if llm_fn is not None:
        decided = _llm_route(request, llm_fn)
        if decided is not None:
            return decided
    return RouteDecision(Mode.ASK, reason="no compute/discovery signal — default to Q&A",
                         signals=[], source="deterministic")


_ROUTE_PROMPT = """Classify the user request into exactly one mode.
ASK      = a question seeking a biological explanation or fact (no data to process).
ANALYZE  = a one-shot task that processes data or runs code to produce a result.
DISCOVER = generate, rank, test, or refine scientific hypotheses (a discovery loop).

REQUEST: {request}

Return JSON exactly: {{"mode":"ask|analyze|discover"}}"""


def _llm_route(request: str, llm_fn: Callable) -> Optional[RouteDecision]:
    from .bridge import _parse_json
    try:
        obj = _parse_json(llm_fn(_ROUTE_PROMPT.format(request=request)))
        m = str(obj.get("mode", "")).lower()
        if m in ("ask", "analyze", "discover"):
            mode = Mode(m)
            depth = classify_depth(request) if mode == Mode.ANALYZE else Depth.FULL
            return RouteDecision(mode, depth, reason="LLM tie-break", source="llm")
    except Exception:
        pass
    return None


__all__ = ["Mode", "Depth", "RouteDecision", "route", "classify_depth"]
