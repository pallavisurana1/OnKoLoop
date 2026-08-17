"""annotate_consequence — Tool wrapper (schema/metadata only).

Implementation lives once in ``biomedical_executor.tools.biomedical_tools`` (also the
sandbox bundle). Returns the molecular consequence (SO term) for a variant — evidence
for ACMG PVS1, and leakage-free (consequence is annotation, not the pathogenicity label).
Live Ensembl VEP with a deterministic offline indel heuristic.
"""

from __future__ import annotations

from ..biomedical_tools import annotate_consequence
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="annotate_consequence",
    description=("Molecular consequence (SO term, e.g. missense_variant, stop_gained, "
                 "frameshift_variant) for a variant via Ensembl VEP, with an offline indel "
                 "heuristic fallback. Evidence for ACMG PVS1 — does NOT look up ClinVar."),
    fn=annotate_consequence,
    inputs=[
        IOField("variant_id", "str", "Canonical chrom-pos-ref-alt id"),
        IOField("chrom", "str", "Chromosome", required=False, default=""),
        IOField("pos", "int", "Position", required=False, default=0),
        IOField("ref", "str", "Reference allele", required=False, default=""),
        IOField("alt", "str", "Alternate allele", required=False, default=""),
        IOField("consequence_hint", "str", "Optional pre-annotated consequence (e.g. the VCF 'MC' field)",
                required=False, default=""),
    ],
    outputs=[
        IOField("consequence", "str", "SO term, or 'unknown'"),
        IOField("is_lof", "bool", "True if a loss-of-function class (used by ACMG PVS1)"),
        IOField("source", "str", "hint | ensembl_vep | offline_heuristic | not_found"),
    ],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=True, cost_hint="seconds"),
    tags=["variant", "annotation", "consequence", "vep"],
)
