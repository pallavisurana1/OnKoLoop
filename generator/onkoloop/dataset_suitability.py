"""Conservative dataset-to-contract suitability gate using metadata only."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

# Keyword signals per modality. Add a tuple here to recognize a new data type without
# touching the matching logic below. This is the deterministic, offline-safe pass and
# always runs first regardless of whether an LLM is available.
MODALITY_KEYWORDS: Dict[str, tuple] = {
    "gene_count_matrix": ("ensembl", "gene", "count", "expression", "rna", "fpkm", "tpm"),
    "sample_metadata": ("sample", "clinical", "metadata", "group", "type", "barcode"),
    "clinical_metadata": ("follow-up", "survival", "vital_status", "days_to"),
    "variant_calls": ("variant", "vcf", "mutation", "genotype"),
    "transcript_or_junction_quantification": ("transcript", "junction", "isoform"),
    "protein_abundance_matrix": ("protein", "peptide", "lfq", "ibaq", "psm", "uniprot", "abundance"),
    "metabolite_intensity_matrix": ("metabolite", "compound", "mz", "retention_time", "hmdb", "kegg"),
    "methylation_matrix": ("methylation", "beta_value", "cpg", "probe_id", "m_value"),
}


def _keyword_match(text: str) -> List[str]:
    found = []
    for modality, keywords in MODALITY_KEYWORDS.items():
        if any(k in text for k in keywords):
            found.append(modality)
    return found


def _llm_classify(llm: Any, data_summary: str) -> List[str]:
    """Constrained pass: match data against modalities ALREADY registered.

    The model may only pick names that already have a registered contract/method
    behind them; it is never allowed to invent a new modality string here. Any
    failure silently falls back to the keyword-only result.
    """
    if llm is None or not data_summary:
        return []
    registry = sorted(MODALITY_KEYWORDS)
    prompt = (
        "Given this dataset summary (columns, dtypes, sample values), decide which of "
        "the following registered data modalities it matches, if any.\n\n"
        f"Registered modalities: {registry}\n\nDataset summary:\n{data_summary[:4000]}\n\n"
        'Return strict JSON: {"modalities": ["<name>", ...]} using only names from the '
        "registered list above. Return an empty list if none apply."
    )
    try:
        from .llm import extract_json
        raw = llm.generate(prompt, system="You classify tabular scientific datasets by modality.",
                            model_role="fast", json_mode=True)
        parsed = extract_json(raw)
        modalities = parsed.get("modalities", []) if isinstance(parsed, dict) else []
        return [m for m in modalities if m in MODALITY_KEYWORDS]
    except Exception:
        return []


def characterize_data(llm: Any, data_summary: str) -> Optional[Dict[str, Any]]:
    """Open-ended, unconstrained read of the data -- same move as handing a CSV to a
    general model and asking "what is this and how would you analyze it," with no
    fixed list of allowed answers.

    This is deliberately NOT gated to MODALITY_KEYWORDS: its entire purpose is to say
    something useful about data this pipeline has never registered a contract for
    (single-cell, spatial, imaging-derived quantification, flow cytometry, whatever
    shows up next). It is advisory only -- callers must never execute an analysis
    based solely on this output. Its job is to hand a human enough detail to decide
    whether to add a new registered modality/contract, the same two-block pattern
    used for proteomics/metabolomics/methylation in analysis_contract.py.
    """
    if llm is None or not data_summary:
        return None
    prompt = (
        "You are looking at a summary of a tabular scientific dataset (columns, dtypes, "
        "sample values, basic stats) with no other context. In plain language:\n"
        "1) What kind of genomics/bioinformatics/biomedical data does this most likely "
        "represent (assay/technology if you can tell -- e.g. bulk RNA-seq counts, "
        "scRNA-seq, spatial transcriptomics, proteomics, methylation array, flow "
        "cytometry, imaging-derived quantification, clinical/phenotype table, or "
        "something else)?\n"
        "2) Which columns support that guess?\n"
        "3) What statistical question could reasonably be asked of this data?\n"
        "4) How confident are you (low/medium/high)?\n\n"
        f"Dataset summary:\n{data_summary[:4000]}\n\n"
        'Return strict JSON: {"likely_modality": "...", "likely_assay": "...", '
        '"supporting_columns": ["..."], "candidate_question": "...", "confidence": "low|medium|high"}'
    )
    try:
        from .llm import extract_json
        raw = llm.generate(
            prompt,
            system=("You are a careful bioinformatician describing an unfamiliar dataset. "
                    "Say what you actually see in the columns; do not assume a specific assay "
                    "you cannot support from the summary."),
            model_role="fast", json_mode=True,
        )
        parsed = extract_json(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def assess(contract: Dict[str, Any], data_summary: str, llm: Optional[Any] = None) -> Dict[str, Any]:
    text = (data_summary or "").lower()
    required = list(contract.get("required_modalities", []) or [])
    metadata = list(contract.get("required_metadata", []) or [])
    found = _keyword_match(text)
    unregistered_modality_proposal = None
    # Only invoke the model when the deterministic pass left a *required* modality
    # unmatched -- keeps the common case fast, offline, and free.
    still_missing = [m for m in required if m not in found]
    if still_missing:
        found.extend(m for m in _llm_classify(llm, data_summary) if m not in found)
        still_missing = [m for m in required if m not in found]
        # The constrained pass (registry-only) also came up empty for a required
        # modality: this is very likely data of a kind nothing here has been vetted
        # for yet. Ask the open-ended question instead of just giving up, and surface
        # whatever it says rather than silently returning "unsuitable" with no context.
        if still_missing:
            unregistered_modality_proposal = characterize_data(llm, data_summary)
    missing_modalities = [x for x in required if x not in found]
    missing_metadata = [x for x in metadata if x.replace(" ", "_") not in text and x.split()[0] not in text]
    warnings = []
    if contract.get("kind") == "differential_expression" and "gene_count_matrix" in found:
        warnings.append("Verify orientation, count scale, group sizes, and sample joins before execution.")
    if "isoform" in str(contract.get("resolution_limit", "")).lower() and "transcript_or_junction_quantification" not in found:
        warnings.append("Resolution mismatch: gene-level data cannot settle the stated isoform claim.")
    if unregistered_modality_proposal:
        warnings.append(
            "No registered modality matched this data. Best-effort, UNVALIDATED read: "
            f"{unregistered_modality_proposal}. This is advisory only -- add a registered "
            "AnalysisContract kind (see analysis_contract.py) before trusting any analysis "
            "of this data."
        )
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
        "unregistered_modality_proposal": unregistered_modality_proposal,
        "note": "This gate reads dataset summaries/schema only; the selected executor must validate real inputs again.",
    }
