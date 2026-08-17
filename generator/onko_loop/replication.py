"""Replication planning without silently fetching or analyzing a second cohort."""
from __future__ import annotations

from typing import Any, Dict


def plan(contract: Dict[str, Any], suitability: Dict[str, Any]) -> Dict[str, Any]:
    kind = str(contract.get("kind", "custom_or_bench"))
    suggestions = {
        "differential_expression": ["independent cohort with matching phenotype labels", "orthogonal protein or single-cell evidence"],
        "survival_association": ["independent clinical cohort with aligned endpoint definitions", "multivariable sensitivity analysis"],
        "isoform_or_splicing": ["independent transcript-level cohort", "junction-level or long-read validation"],
        "variant_association": ["independent variant cohort with matched calling pipeline", "orthogonal functional assay"],
    }
    return {
        "status": "proposed_not_executed",
        "analysis_kind": kind,
        "recommended_replication": suggestions.get(kind, ["independent cohort matching the stated scope", "orthogonal assay"]),
        "eligibility": "A scientist must approve the cohort, access terms, phenotype definition, and input contract before any retrieval or execution.",
        "current_dataset_status": suitability.get("status", "unknown"),
        "network_or_data_access": "not attempted",
    }

