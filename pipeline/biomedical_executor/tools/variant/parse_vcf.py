"""parse_vcf — Tool wrapper (schema/metadata only).

The implementation lives once in ``biomedical_executor.tools.biomedical_tools`` —
the same module that is copied into the executor sandbox — so the registered Tool
and the sandbox bundle can never drift. This file only declares the Tool contract
and points ``fn`` at the single canonical implementation.
"""

from __future__ import annotations

from ..biomedical_tools import parse_vcf
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="parse_vcf",
    description=("Parse and normalize an uploaded VCF or CSV variant file into a "
                 "canonical list of variants with stable variant_id "
                 "(chrom-pos-ref-alt), carrying through INFO sub-fields (MC, AF_EXAC, "
                 "etc.) when present. Always the first step."),
    fn=parse_vcf,
    inputs=[IOField("path", "str", "Path to a .vcf or .csv variant file")],
    outputs=[IOField("variants", "list", "List of normalized variant records"),
             IOField("n_variants", "int", "Number of variants parsed")],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=False, cost_hint="seconds"),
    tags=["variant", "io", "parse"],
)
