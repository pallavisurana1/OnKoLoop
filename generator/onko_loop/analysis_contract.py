"""Typed, auditable analysis contracts derived from comparison cards.

These contracts are plans, not execution.  An executor must validate the contract against a
registered capability before it runs; this keeps a natural-language hypothesis from selecting an
incompatible analysis merely because its tool name sounds relevant.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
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


def build_contract(h: Any) -> AnalysisContract:
    text = " ".join(str(x or "") for x in [getattr(h, "statement", ""), getattr(h, "mechanism", ""),
                                               getattr(h, "decisive_test", ""), getattr(h, "scope", "")]).lower()
    question = getattr(h, "discriminating_prediction", "") or getattr(h, "statement", "")
    controls = ["pre-specified comparator", "negative or matched control", "confounder assessment"]
    if any(x in text for x in ("survival", "hazard", "kaplan", "cox")):
        return AnalysisContract("survival_association", question, ["molecular_measurement", "clinical_metadata"],
            ["patient identifier", "follow-up time", "event indicator", "covariates"], "hazard or survival difference",
            controls, ["adequate events", "proportional-hazards diagnostics", "pre-specified covariates"],
            ["Kaplan-Meier", "Cox proportional hazards"], "Observational association; cannot establish causality.",
            "needs_data", "The comparison card invokes survival or hazard.")
    if any(x in text for x in ("isoform", "transcript", "splice", "promoter")):
        return AnalysisContract("isoform_or_splicing", question, ["transcript_or_junction_quantification", "sample_metadata"],
            ["sample identifier", "comparison factor", "batch/covariates if present"], "isoform usage or splicing change",
            controls, ["transcript/junction-level measurements", "replicates per group"],
            ["differential transcript usage", "differential splicing"],
            "Gene-level expression cannot test an isoform or splice claim.", "needs_data",
            "The claim requires transcript-level resolution.")
    if any(x in text for x in ("expression", "rna", "gene", "differential", "tumour", "tumor", "normal")):
        return AnalysisContract("differential_expression", question, ["gene_count_matrix", "sample_metadata"],
            ["sample identifier", "group factor", "batch/covariates if present"], "effect size and FDR per gene",
            controls, ["integer count input or validated transform recovery", "at least 3 samples per group", "QC and filtering"],
            ["ClawBio rnaseq-de / PyDESeq2", "edgeR", "limma-voom"],
            "Bulk RNA-seq cannot distinguish tumor-intrinsic expression from cell-composition effects without additional evidence.",
            "needs_data", "The claim refers to gene-expression comparison.")
    if any(x in text for x in ("mutation", "variant", "somatic", "genotype")):
        return AnalysisContract("variant_association", question, ["variant_calls", "sample_metadata"],
            ["sample identifier", "variant annotation", "phenotype or group"], "variant frequency/effect association",
            controls, ["coverage/QC", "multiple-testing correction", "ancestry/batch assessment"],
            ["variant burden test", "Fisher/exact association", "regression"],
            "Association of called variants cannot establish molecular mechanism.", "needs_data",
            "The claim invokes variants or genotype.")
    return AnalysisContract("custom_or_bench", question, [], [], "pre-specified measurable discriminator", controls,
        ["named input modality", "pre-specified comparator", "measurable endpoint"], [],
        "No validated generic executor should be assumed.", "not_ready",
        "No supported computational modality was identified from the comparison card.")

