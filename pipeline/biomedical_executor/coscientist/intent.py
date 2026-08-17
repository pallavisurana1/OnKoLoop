"""Mode-3 prompt intent — QUESTION / HYPOTHESIS / TASK, with the data inventory in view.

Mode 3 is "data + a prompt", and the prompt is the only source of intent. It carries one of
three intents, and each routes to a different first agent:

  * **HYPOTHESIS** — "is LDHC associated with survival here?" — a falsifiable claim → straight
    to Requirements → Executor, no generation. A user hypothesis passes the SAME gate and
    scoring as a generated one; a vague user hypothesis must not skip the bar.
  * **QUESTION** — "what drives resistance in this cohort?" — open-ended → the Generator,
    seeded by the prompt + the data, then the normal loop.
  * **TASK** — "run differential expression, tumour vs normal" — an imperative computation →
    straight to the Executor, no hypothesis at all.

This is a NARROWER classification than `router.py`'s Ask/Analyze/Discover (which decides
whether to enter the loop at all). By the time we are here, mode 3 is already chosen; this only
decides which door inside it. The two share the keyword-vote-then-LLM-tiebreak shape, but the
vocabularies and the outputs differ, so it is its own module rather than an overload of `route`.

The data inventory is passed to the LLM tiebreak (never the values — schema only, the §5 line),
because "LDHC" in a prompt means something different when the data has an LDHC column. Default
is HYPOTHESIS when a gene/claim shape is present, else TASK — because with data + an imperative
the safe reading is "do this computation", and inventing a hypothesis nobody stated is the
failure mode the whole system guards against.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class Intent(str, Enum):
    QUESTION = "question"       # → Generator (seeded by prompt + data)
    HYPOTHESIS = "hypothesis"   # → Requirements (same gate + scoring as generated)
    TASK = "task"               # → Executor (no hypothesis)


@dataclass
class IntentDecision:
    intent: Intent
    reason: str = ""
    signals: list[str] = field(default_factory=list)
    source: str = "deterministic"    # deterministic | llm

    def to_dict(self) -> dict:
        return {"intent": self.intent.value, "reason": self.reason,
                "signals": self.signals, "source": self.source}


# ── vocabularies ──────────────────────────────────────────────────────────────────────
# QUESTION: open-ended interrogatives seeking an explanation, not a single named claim.
_QUESTION = [
    "what drives", "what causes", "why is", "why do", "why are", "how does", "how do",
    "what explains", "what are the", "which factors", "what underlies", "explore",
    "what distinguishes", "characterise", "characterize", "what predicts",
]
# HYPOTHESIS: a falsifiable assertion or a yes/no about a specific relationship.
_HYPOTHESIS = [
    "is associated", "associated with", "is linked", "linked to", "correlates with",
    "is a driver", "drives", "predicts", "is higher in", "is lower in", "is enriched",
    "is expressed in", "does ", "is there an association", "hypothesis:", "we hypothesize",
    "is related to", "depends on", "is required for",
]
# TASK: an imperative to run a computation. Verbs first — an imperative usually leads.
_TASK = [
    "run ", "compute", "calculate", "perform ", "differential expression", "cluster",
    "normalize", "normalise", "align", "call variants", "annotate", "plot", "generate a",
    "produce a", "make a", "filter", "rank the", "score the", "quantify", "tabulate",
]

# A yes/no interrogative about a specific relationship is a HYPOTHESIS in disguise ("is X
# associated with Y?"), not an open QUESTION — checked separately so the '?' doesn't force it.
_YESNO = re.compile(r"^\s*(is|are|does|do|has|have|can|could|would)\b", re.IGNORECASE)

# An open interrogative opener ("what/why/how/which drives…") is a QUESTION even when a
# hypothesis keyword ("drives") appears inside it — the opener decides, not the incidental verb.
_QUESTION_OPENER = re.compile(
    r"^\s*(what|why|how|which factors|what factors|explore|characteri[sz]e)\b", re.IGNORECASE)


def _hits(hay: str, vocab: list[str]) -> list[str]:
    return [w for w in vocab if w in hay]


_GENE_RE = re.compile(r"\b[A-Z][A-Z0-9]{2,9}\b")


def _looks_like_hypothesis(request: str) -> bool:
    """A specific-claim shape: a yes/no opener plus a named entity (a gene-like token)."""
    return bool(_YESNO.match(request) and _GENE_RE.search(request))


def classify(prompt: str, *, inventory: str = "",
             llm_fn: Optional[Callable] = None) -> IntentDecision:
    """Classify a mode-3 prompt into QUESTION / HYPOTHESIS / TASK.

    Order: a specific-claim shape (yes/no + a gene) is a HYPOTHESIS first, because "is LDHC
    associated with survival?" opens like a question but is a testable claim. Then the keyword
    vote. Then an LLM tiebreak with the schema-only inventory in view. The default is the safe
    one — TASK for an imperative-ish prompt, HYPOTHESIS when a claim shape is present — never
    QUESTION, because generating hypotheses nobody asked for is the expensive wrong turn.
    """
    text = prompt.strip()
    hay = f" {text.lower()} "

    q = _hits(hay, _QUESTION)
    h = _hits(hay, _HYPOTHESIS)
    t = _hits(hay, _TASK)

    # 1) a specific yes/no claim about a named entity is a hypothesis, even with a '?'
    if _looks_like_hypothesis(text):
        return IntentDecision(Intent.HYPOTHESIS,
                              reason="a yes/no claim about a named entity", signals=h or ["yes/no+gene"])

    # 1b) an open interrogative opener is a QUESTION, even if a hypothesis keyword appears inside
    if _QUESTION_OPENER.match(text) and not _YESNO.match(text):
        return IntentDecision(Intent.QUESTION, reason="open interrogative opener",
                              signals=q or ["what/why/how"])

    # 2) keyword vote — strongest category wins; ties break toward the more conservative door
    scores = {Intent.QUESTION: len(q), Intent.HYPOTHESIS: len(h), Intent.TASK: len(t)}
    best = max(scores.values())
    if best > 0:
        # An imperative task verb at the very start is a strong TASK signal — weight it.
        if t and re.match(r"^\s*(run|compute|calculate|perform|plot|filter|rank|score|"
                          r"normalize|normalise|align|annotate|cluster|quantify|tabulate)\b",
                          text, re.IGNORECASE):
            return IntentDecision(Intent.TASK, reason=f"imperative task verb: {t[:3]}", signals=t)
        winners = [k for k, v in scores.items() if v == best]
        if len(winners) == 1:
            w = winners[0]
            return IntentDecision(w, reason=f"keyword vote {w.value}: "
                                  f"{ {Intent.QUESTION:q, Intent.HYPOTHESIS:h, Intent.TASK:t}[w][:3] }",
                                  signals={Intent.QUESTION: q, Intent.HYPOTHESIS: h, Intent.TASK: t}[w])

    # 3) LLM tiebreak, with the schema-only inventory in view (never the values)
    if llm_fn is not None:
        decided = _llm_classify(text, inventory, llm_fn)
        if decided is not None:
            return decided

    # 4) safe default: a claim shape → HYPOTHESIS; otherwise TASK. Never QUESTION by default.
    if h or _GENE_RE.search(text):
        return IntentDecision(Intent.HYPOTHESIS, reason="claim-shaped default", signals=h)
    return IntentDecision(Intent.TASK, reason="imperative default (no claim shape)", signals=t)


_PROMPT = """Classify the user's request about their data into exactly one intent.
HYPOTHESIS = a specific falsifiable claim to test (e.g. "LDHC is associated with survival").
QUESTION   = an open-ended question to explore (e.g. "what drives resistance in this cohort?").
TASK       = an imperative computation to run (e.g. "run differential expression").

DATA (schema only): {inventory}
REQUEST: {request}

Return JSON exactly: {{"intent":"hypothesis|question|task"}}"""


def _llm_classify(request: str, inventory: str, llm_fn: Callable) -> Optional[IntentDecision]:
    from .bridge import _parse_json
    try:
        obj = _parse_json(llm_fn(_PROMPT.format(request=request, inventory=inventory[:1500])))
        m = str(obj.get("intent", "")).lower()
        if m in ("hypothesis", "question", "task"):
            return IntentDecision(Intent(m), reason="LLM tiebreak", source="llm")
    except Exception:
        pass
    return None


__all__ = ["Intent", "IntentDecision", "classify"]
