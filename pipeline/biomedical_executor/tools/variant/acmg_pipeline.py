"""acmg_pipeline — Tool wrapper (schema/metadata only).

Implementation lives once in ``biomedical_executor.tools.biomedical_tools`` (also the
sandbox bundle). The recommended ONE-SHOT, LEAKAGE-FREE classifier: chains
annotate_consequence + gene_lof_intolerance + query_gnomad + score_missense -> acmg_classify
for a single variant, and NEVER queries ClinVar. This is what the validation harness calls
per variant (docs/Validation_Protocol.md §6).
"""

from __future__ import annotations

from ..biomedical_tools import acmg_pipeline
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="acmg_pipeline",
    description=("ONE-SHOT leakage-free ACMG classification for a variant: gathers "
                 "consequence + gene LOF-intolerance + gnomAD allele frequency + AlphaMissense, "
                 "then applies the ACMG combining rules. Never queries ClinVar. Prefer this for "
                 "end-to-end variant classification when reasoning to a call (not looking one up)."),
    fn=acmg_pipeline,
    inputs=[
        IOField("variant_id", "str", "Canonical chrom-pos-ref-alt id"),
        IOField("chrom", "str", "Chromosome", required=False, default=""),
        IOField("pos", "int", "Position", required=False, default=0),
        IOField("ref", "str", "Reference allele", required=False, default=""),
        IOField("alt", "str", "Alternate allele", required=False, default=""),
        IOField("gene", "str", "HGNC gene symbol", required=False, default=""),
        IOField("consequence_hint", "str", "Optional pre-annotated consequence (VCF 'MC' field)",
                required=False, default=""),
    ],
    outputs=[
        IOField("classification", "str", "ACMG 5-tier"),
        IOField("binary", "str", "Pathogenic | Benign | Uncertain"),
        IOField("criteria", "list", "ACMG criteria that fired"),
        IOField("evidence", "dict", "Gathered evidence + sources"),
    ],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=True, cost_hint="seconds"),
    tags=["variant", "classification", "acmg", "pipeline", "leakage-free"],
)
