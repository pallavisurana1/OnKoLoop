"""Typed, auditable analysis contracts supplied by comparison cards.

These contracts are plans, not execution. Their scientific meaning must be stated explicitly by
the proposing agent; this module validates and normalizes that structure but never guesses an
analysis from words in the hypothesis.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass
class AnalysisContract:
    kind: str
    question: str
    required_modalities: List[str]
    required_metadata: List[str]
    primary_outcome: str
    controls: List[str]
    minimum_requirements: List[str]
    admissible_methods: List[str]
    resolution_limit: str
    status: str
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _text_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def build_contract(h: Any) -> AnalysisContract:
    """Normalize an explicitly supplied contract; never infer one from prose keywords."""
    raw = getattr(h, "analysis_contract", {}) or {}
    question = getattr(h, "discriminating_prediction", "") or getattr(h, "statement", "")
    if not isinstance(raw, dict) or not str(raw.get("kind", "")).strip():
        return AnalysisContract(
            "custom_or_bench", question, [], [], "pre-specified measurable discriminator",
            ["pre-specified comparator", "negative or matched control", "confounder assessment"],
            ["explicit typed analysis contract", "named input modality", "measurable endpoint"],
            [], "No analysis resolution was declared.", "not_ready",
            "The proposing agent did not supply a typed analysis contract; no method was guessed from prose.")

    required_modalities = _text_list(raw.get("required_modalities"))
    status = str(raw.get("status") or ("needs_data" if required_modalities else "not_ready"))
    return AnalysisContract(
        kind=str(raw["kind"]).strip(),
        question=str(raw.get("question") or question),
        required_modalities=required_modalities,
        required_metadata=_text_list(raw.get("required_metadata")),
        primary_outcome=str(raw.get("primary_outcome") or ""),
        controls=_text_list(raw.get("controls")),
        minimum_requirements=_text_list(raw.get("minimum_requirements")),
        admissible_methods=_text_list(raw.get("admissible_methods")),
        resolution_limit=str(raw.get("resolution_limit") or ""),
        status=status,
        rationale=str(raw.get("rationale") or "Explicit contract supplied by the proposing agent."),
    )
