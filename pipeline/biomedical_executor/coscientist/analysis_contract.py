"""Small, explicit contracts between the planner and execution backends.

The model chooses the analysis; this module only normalizes the choice and validates the
minimum information required by a backend. Keeping this separate from an individual skill
prevents an RNA-seq-specific assumption from leaking into every run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class AnalysisSpec:
    kind: str
    plan: tuple[str, ...] = field(default_factory=tuple)
    contrast: tuple[str, str] | None = None
    preferred_backends: tuple[str, ...] = field(default_factory=tuple)
    factor: str = ""
    levels: tuple[str, ...] = field(default_factory=tuple)
    value_transform: str = "unknown"
    preferred_tools: tuple[str, ...] = field(default_factory=tuple)
    outputs: tuple[str, ...] = field(default_factory=tuple)
    modalities: tuple[str, ...] = field(default_factory=tuple)
    capability_terms: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_differential_expression(self) -> bool:
        return self.kind == "differential_expression"


def from_requirements(*, statement: str = "", claim: str = "",
                      plan: Iterable[str] = (), analysis_spec: dict | None = None) -> AnalysisSpec:
    """Build a backend-neutral spec from the RequirementsAgent's output.

    This is deliberately conservative: only an explicit DE request selects the registered DE
    adapter.  Clustering, survival, enrichment, and unknown analyses remain on the generic
    executor until they have their own validated adapter.
    """
    text = " ".join([statement, claim, *map(str, plan)]).lower()
    de_terms = ("differential expression", "differentially expressed", "de analysis",
                "de_seq", "deseq2", "edger", "limma")
    raw = analysis_spec if isinstance(analysis_spec, dict) else {}
    kind = str(raw.get("kind", "")).strip().lower()
    if kind not in {"differential_expression", "gwas_association", "survival", "clustering", "enrichment",
                    "correlation", "other"}:
        kind = "differential_expression" if any(term in text for term in de_terms) else "generic"
    levels = tuple(str(x).strip() for x in (raw.get("levels") or []) if str(x).strip())
    contrast_raw = raw.get("contrast") or []
    contrast = tuple(str(x).strip() for x in contrast_raw[:2]) if len(contrast_raw) >= 2 else None
    return AnalysisSpec(
        kind=kind, plan=tuple(map(str, plan)), contrast=contrast,
        preferred_backends=(("clawbio", "codegen") if kind == "differential_expression" else
                            ("validated_gwas_catalog_audit", "codegen") if kind == "gwas_association" else
                            ("codegen",)),
        factor=str(raw.get("factor", "") or "").strip(), levels=levels,
        value_transform=str(raw.get("value_transform", "unknown") or "unknown").strip().lower(),
        preferred_tools=tuple(str(x).strip() for x in (raw.get("preferred_tools") or []) if str(x).strip()),
        outputs=tuple(str(x).strip() for x in (raw.get("outputs") or []) if str(x).strip()),
        modalities=tuple(str(x).strip().lower() for x in (raw.get("modalities") or []) if str(x).strip()),
        capability_terms=tuple(str(x).strip().lower() for x in (raw.get("capability_terms") or []) if str(x).strip()),
    )
