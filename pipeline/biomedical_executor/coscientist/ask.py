"""Ask mode (Phase 4.1) — biological Q&A, tool-informed, NO code execution.

The cheap path the router sends plain questions to, so the Biomni-like general assistant
survives alongside the discovery loop (the "don't collapse the router into the loop" rule).
Ask does NOT plan, generate code, or run anything — it answers directly, grounded in what this
system actually knows: the registered tool catalog (capabilities) and the curated know-how
(thresholds/recipes). That grounding keeps answers honest about the system's own scope and
avoids inventing capabilities it doesn't have.

Sovereign default: with no LLM backend, Ask returns a deterministic capability-grounded
response (the catalog + know-how) rather than failing — useful offline and in CI.

stdlib-only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Answer:
    text: str
    grounded_on: list[str] = field(default_factory=list)   # what context was injected
    source: str = "deterministic"                          # deterministic | llm

    def to_dict(self) -> dict:
        return {"text": self.text, "grounded_on": self.grounded_on, "source": self.source}


# Curated know-how surfaced to Ask (the "know-how" store of the storage model, prompt-injected).
# Kept small and factual — thresholds/recipes the tools already encode.
_KNOW_HOW = [
    "Variant classification uses ACMG/AMP 2015 rules (Table 5 combining logic).",
    "gnomAD allele frequency >= 5% triggers BA1 (stand-alone benign); >= 1% supports BS1.",
    "AlphaMissense pathogenicity cutoff ~0.564; only applies to missense variants.",
    "PVS1 (null variant) requires a loss-of-function consequence in a LOF-intolerant gene.",
    "Classification is leakage-free: it never looks the answer up in ClinVar.",
]


def _catalog_context(registry) -> tuple[str, list[str]]:
    """Plain-text capability list from the live tool registry (+ graduated skills)."""
    lines, names = [], []
    for t in registry.all():
        lines.append(f"- {t.name}: {t.description}")
        names.append(t.name)
    return "\n".join(lines), names


_ASK_SYSTEM = ("You are a sovereign biomedical assistant. Answer the user's question clearly and "
               "accurately. Ground your answer in the SYSTEM CAPABILITIES and KNOW-HOW provided; "
               "if the question needs data processing or a hypothesis test, say so and name the "
               "capability rather than fabricating a result. Be concise.")


def _prompt(question: str, catalog: str, know_how: str) -> str:
    return (f"SYSTEM CAPABILITIES (registered tools):\n{catalog}\n\n"
            f"KNOW-HOW:\n{know_how}\n\n"
            f"QUESTION: {question}")


def answer(question: str, *, registry=None, llm_fn: Optional[Callable] = None) -> Answer:
    """Answer a biological question, grounded in the tool catalog + know-how.

    `registry` defaults to the live variant registry (+ any promoted graduated skills). With no
    `llm_fn`, returns a deterministic capability-grounded answer instead of failing."""
    if registry is None:
        from ..tools.variant import build_variant_registry
        from ..tools.skills import register_active_skills
        registry = build_variant_registry()
        register_active_skills(registry)

    catalog, names = _catalog_context(registry)
    know_how = "\n".join(f"- {k}" for k in _KNOW_HOW)
    grounded = names + ["know_how"]

    if llm_fn is None:
        text = (
            "No LLM backend is configured, so here is a capability-grounded response.\n\n"
            f"Question: {question}\n\n"
            "This assistant can answer using the following registered capabilities:\n"
            f"{catalog}\n\nRelevant know-how:\n{know_how}\n\n"
            "Run with --backend openrouter|argo for a synthesized natural-language answer."
        )
        return Answer(text, grounded, source="deterministic")

    try:
        text = llm_fn(_prompt(question, catalog, know_how), _ASK_SYSTEM)
        return Answer(text.strip(), grounded, source="llm")
    except Exception as e:
        return Answer(f"[ask error: {type(e).__name__}: {e}]", grounded, source="deterministic")


__all__ = ["Answer", "answer"]
