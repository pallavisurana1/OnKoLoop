"""score_missense — Tool wrapper (schema/metadata only).

Implementation lives once in ``biomedical_executor.tools.biomedical_tools`` (also the
sandbox bundle). This file only declares the Tool contract. The impl looks up an
AlphaMissense score from a bundled table, then the Ensembl VEP REST API; only applies
to single-nucleotide missense substitutions.
"""

from __future__ import annotations

from ..biomedical_tools import score_missense
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="score_missense",
    description=(
        "Predict whether a missense variant (single DNA letter change that swaps one "
        "amino acid for another) is harmful, using AlphaMissense scores from 0 to 1. "
        "Higher score = more likely to cause disease. "
        "Thresholds: >=0.564 likely pathogenic, <=0.34 likely benign. "
        "Only applies to single-nucleotide substitutions — not indels or non-coding variants."
    ),
    fn=score_missense,
    inputs=[
        IOField("variant_id", "str", "Canonical chrom-pos-ref-alt id from parse_vcf"),
        IOField("ref", "str", "Reference allele (e.g. 'A')", required=False, default=""),
        IOField("alt", "str", "Alternate allele (e.g. 'G')", required=False, default=""),
        IOField("consequence", "str", "Known consequence (from annotate_consequence); non-missense -> not_applicable",
                required=False, default=""),
    ],
    outputs=[
        IOField("score", "float", "AlphaMissense score 0-1, or None if unavailable"),
        IOField("call", "str", "likely_pathogenic | ambiguous | likely_benign | not_applicable | score_unavailable"),
        IOField("source", "str", "alphamissense_table | ensembl_vep | not_found"),
    ],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=True, cost_hint="seconds"),
    tags=["variant", "missense", "pathogenicity", "alphamissense"],
)
