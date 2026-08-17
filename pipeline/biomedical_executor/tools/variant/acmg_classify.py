"""acmg_classify — Tool wrapper (schema/metadata only).

Implementation lives once in ``biomedical_executor.tools.biomedical_tools`` (also the
sandbox bundle). A FROZEN, VETTED tool (Development_Path.md P3, tier-1): the ACMG/AMP
2015 combining rules are deterministic and validated against Table 5 by
``biomedical_executor/tools/test_acmg.py``.

This is the LEAKAGE-FREE classification path — it reasons from primary evidence
(consequence + gnomAD AF + AlphaMissense) and never looks up ClinVar, so it is the
classifier to use for a leakage-free benchmark (docs/Validation_Protocol.md §6).
"""

from __future__ import annotations

from ..biomedical_tools import acmg_classify
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="acmg_classify",
    description=(
        "LEAKAGE-FREE ACMG/AMP variant classification from primary evidence "
        "(molecular consequence + gnomAD allele frequency + AlphaMissense score). "
        "Maps evidence to ACMG criteria, then applies the 2015 combining rules. "
        "Does NOT look up ClinVar. Returns a 5-tier classification, a binary call, and "
        "the criteria that fired. Prefer this over query_clinvar+classify_variant when "
        "the goal is to reason to a call rather than look one up."
    ),
    fn=acmg_classify,
    inputs=[
        IOField("consequence", "str", "Molecular consequence (e.g. missense_variant, stop_gained)",
                required=False, default=""),
        IOField("gnomad_af", "float", "gnomAD allele frequency (from query_gnomad)",
                required=False, default=None),
        IOField("alphamissense_score", "float", "AlphaMissense score 0-1 (from score_missense)",
                required=False, default=None),
        IOField("gene_lof_intolerant", "bool", "True if loss-of-function is a known disease mechanism for the gene",
                required=False, default=False),
    ],
    outputs=[
        IOField("classification", "str", "ACMG 5-tier: Pathogenic | Likely pathogenic | Uncertain significance | Likely benign | Benign"),
        IOField("binary", "str", "Pathogenic | Benign | Uncertain"),
        IOField("criteria", "list", "ACMG criteria codes that fired (e.g. ['PVS1','PM2'])"),
        IOField("rationale", "str", "Which combining outcome fired"),
    ],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=False, cost_hint="seconds"),
    tags=["variant", "classification", "acmg", "frozen", "leakage-free"],
)
