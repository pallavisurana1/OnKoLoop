"""Conservative dataset-to-contract suitability gate using metadata only."""
from __future__ import annotations

from typing import Any, Dict


def assess(contract: Dict[str, Any], data_summary: str) -> Dict[str, Any]:
    text = (data_summary or "").lower()
    required = list(contract.get("required_modalities", []) or [])
    metadata = list(contract.get("required_metadata", []) or [])
    found = []
    if any(x in text for x in ("ensembl", "gene", "count", "expression", "rna")):
        found.append("gene_count_matrix")
    if any(x in text for x in ("sample", "clinical", "metadata", "group", "type", "barcode")):
        found.append("sample_metadata")
    if any(x in text for x in ("follow-up", "survival", "vital_status", "days_to")):
        found.append("clinical_metadata")
    if any(x in text for x in ("variant", "vcf", "mutation")):
        found.append("variant_calls")
    if any(x in text for x in ("transcript", "junction", "isoform")):
        found.append("transcript_or_junction_quantification")
    missing_modalities = [x for x in required if x not in found]
    missing_metadata = [x for x in metadata if x.replace(" ", "_") not in text and x.split()[0] not in text]
    warnings = []
    if contract.get("kind") == "differential_expression" and "gene_count_matrix" in found:
        warnings.append("Verify orientation, count scale, group sizes, and sample joins before execution.")
    if "isoform" in str(contract.get("resolution_limit", "")).lower() and "transcript_or_junction_quantification" not in found:
        warnings.append("Resolution mismatch: gene-level data cannot settle the stated isoform claim.")
    if not data_summary:
        status = "no_dataset_supplied"
    elif missing_modalities:
        status = "unsuitable"
    elif missing_metadata:
        status = "partial"
    else:
        status = "suitable_pending_schema_validation"
    return {
        "status": status, "required_modalities": required, "detected_modalities": sorted(set(found)),
        "missing_modalities": missing_modalities, "missing_metadata": missing_metadata,
        "warnings": warnings, "uses_raw_data": False,
        "note": "This gate reads dataset summaries/schema only; the selected executor must validate real inputs again.",
    }

