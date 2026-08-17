"""gene_lof_intolerance — Tool wrapper (schema/metadata only).

Implementation lives once in ``biomedical_executor.tools.biomedical_tools`` (also the
sandbox bundle). Reports whether loss-of-function is an established disease mechanism for
a gene — the gate for ACMG PVS1. Curated table (truth) with live gnomAD gene-constraint
fallback (pLI / LOEUF proxy). The full gnomAD constraint table is a data-lake candidate.
"""

from __future__ import annotations

from ..biomedical_tools import gene_lof_intolerance
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="gene_lof_intolerance",
    description=("Whether loss-of-function is an established disease mechanism for a gene "
                 "(gates ACMG PVS1). Curated table first, then live gnomAD gene constraint "
                 "(pLI >= 0.9 or LOEUF < 0.35 => intolerant)."),
    fn=gene_lof_intolerance,
    inputs=[IOField("gene", "str", "HGNC gene symbol (e.g. BRCA1)")],
    outputs=[
        IOField("lof_intolerant", "bool", "True | False | None (unknown)"),
        IOField("pli", "float", "gnomAD pLI (live path only)"),
        IOField("loeuf", "float", "gnomAD LOEUF (live path only)"),
        IOField("source", "str", "curated_table | gnomad_constraint | unknown | no_gene"),
    ],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=True, cost_hint="seconds"),
    tags=["variant", "gene", "constraint", "gnomad", "pvs1"],
)
