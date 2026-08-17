"""query_gnomad — Tool wrapper (schema/metadata only).

Implementation lives once in ``biomedical_executor.tools.biomedical_tools`` (also the
sandbox bundle). This file only declares the Tool contract. The impl posts a GraphQL
query to the gnomAD API, then falls back to a small bundled offline table.
"""

from __future__ import annotations

from ..biomedical_tools import query_gnomad
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="query_gnomad",
    description=("Look up population allele frequency (gnomAD) for a variant. "
                 "High frequency is strong evidence against pathogenicity."),
    fn=query_gnomad,
    inputs=[IOField("variant_id", "str", "Canonical chrom-pos-ref-alt id")],
    outputs=[IOField("allele_frequency", "float", "Max gnomAD AF (None if absent)"),
             IOField("frequency_band", "str", "common|low_freq|rare|absent"),
             IOField("source", "str", "gnomad_api | offline_table | not_found")],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=True, cost_hint="seconds"),
    tags=["variant", "population", "annotation", "gnomad"],
)
