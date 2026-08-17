"""classify_variant — Tool wrapper (schema/metadata only).

Implementation lives once in ``biomedical_executor.tools.biomedical_tools`` (also the
sandbox bundle). Previously this reducer existed ONLY in the bundle and was never a
registered Tool — invisible to retrieval, planning, typing, and validation. Registering
it here closes that drift.

It reduces multi-source evidence (ClinVar significance, gnomAD allele frequency,
AlphaMissense score) to a binary Pathogenic / Benign / Uncertain call via fixed
ACMG-style rules (first match wins). Returns a bare string (not a dict) — it is a
terminal reducer, not an annotation lookup.
"""

from __future__ import annotations

from ..biomedical_tools import classify_variant
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="classify_variant",
    description=("Reduce multi-evidence (ClinVar significance, gnomAD allele frequency, "
                 "AlphaMissense score) to a binary Pathogenic / Benign / Uncertain call "
                 "via fixed ACMG-style rules (first match wins). The final classification step. "
                 "Returns a plain string, not a dict."),
    fn=classify_variant,
    inputs=[
        IOField("clinical_significance", "str", "ClinVar classification string (from query_clinvar)"),
        IOField("allele_frequency", "float", "gnomAD allele frequency (from query_gnomad)",
                required=False, default=None),
        IOField("missense_score", "float", "AlphaMissense score 0-1 (from score_missense)",
                required=False, default=None),
    ],
    outputs=[IOField("call", "str", "Pathogenic | Benign | Uncertain (bare string return)")],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=False, cost_hint="seconds"),
    tags=["variant", "classification", "acmg", "reducer"],
)
