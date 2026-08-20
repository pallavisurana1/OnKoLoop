"""Capability-first executor selection.

Agents name an analytical *kind* and input/output contract; they never pick an executable by
string matching a tool name.  An executor is accepted only if a registered adapter validates
that contract.  ClawBio can contribute more skills over time, but an unknown skill is treated
as discoverable context, not permission to send arbitrary user data to an unvalidated command.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .analysis_contract import AnalysisSpec


@dataclass(frozen=True)
class CapabilitySelection:
    kind: str
    requested_backend: str
    executor: str
    status: str                 # executable | generic_codegen | unavailable
    reason: str
    required_modalities: tuple[str, ...]
    expected_outputs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# These are contracts, not tool names. Adding a new executor means registering its capability
# family once; it does not require teaching the agent which binary happens to implement it.
_CONTRACTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "differential_expression": (("count_matrix", "sample_metadata"),
                                  ("results_table", "qc", "pca", "ma_plot")),
    "survival": (("sample_metadata", "survival_outcomes"),
                 ("survival_table", "kaplan_meier", "cox_model")),
    "clustering": (("expression_matrix",), ("cluster_labels", "qc", "embedding")),
    "enrichment": (("gene_set",), ("enrichment_table",)),
    "correlation": (("feature_matrix", "outcomes"), ("association_table",)),
}


def select(spec: AnalysisSpec, requested_backend: str) -> CapabilitySelection:
    """Choose a safely executable backend for a normalized analysis specification."""
    backend = (requested_backend or "").strip().lower()
    required, outputs = _CONTRACTS.get(spec.kind, (spec.modalities, spec.outputs))
    if spec.kind == "differential_expression":
        if backend == "clawbio":
            return CapabilitySelection(spec.kind, backend, "clawbio_rnaseq", "executable",
                                       "ClawBio RNA-seq skill satisfies the count-matrix + sample-metadata DE contract.",
                                       required, outputs)
        if backend == "local":
            return CapabilitySelection(spec.kind, backend, "native_pydeseq2", "executable",
                                       "Native PyDESeq2 satisfies the count-matrix + sample-metadata DE contract.",
                                       required, outputs)
        if backend == "nextflow":
            return CapabilitySelection(spec.kind, backend, "nextflow_local_de", "executable",
                                       "Nextflow-orchestrated pipeline (validate -> PyDESeq2/ClawBio -> "
                                       "enrich -> figures) satisfies the count-matrix + sample-metadata DE contract.",
                                       required, outputs)
    # The generic executor is intentionally the safe extensibility path for arbitrary analyses.
    # It receives the agent's normalized spec and data inventory, produces a structured result,
    # and can later be replaced by a registered local ClawBio/native adapter for this contract.
    return CapabilitySelection(spec.kind, backend, "generic_executor", "generic_codegen",
                               "No validated specialized adapter is registered for this analysis contract yet; route to the bounded generic executor.",
                               required, outputs)
