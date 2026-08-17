"""query_clinvar — Tool wrapper (schema/metadata only).

Implementation lives once in ``biomedical_executor.tools.biomedical_tools`` (also the
sandbox bundle). This file only declares the Tool contract.

ClinVar is NCBI's public database of clinical variant interpretations. The impl tries
the live NCBI E-utilities API first, then a small bundled offline table.

On Polaris compute nodes, network calls require the ALCF proxy:
    export http_proxy=http://proxy.alcf.anl.gov:3128
    export https_proxy=http://proxy.alcf.anl.gov:3128

Optional env vars to avoid NCBI rate limits (15 req/s anonymous -> 100 req/s with key):
    NCBI_API_KEY — get one free at https://www.ncbi.nlm.nih.gov/account/

NOTE (validation): query_clinvar returns the *answer* for variants already in ClinVar.
For a leakage-free reasoning benchmark it must be disabled (see docs/Validation_Protocol.md §6).
"""

from __future__ import annotations

from ..biomedical_tools import query_clinvar
from ..contract import Tool, IOField, ToolMetadata, ExecMode

TOOL = Tool(
    name="query_clinvar",
    description=("Look up the known ClinVar germline clinical classification for a "
                 "variant (Pathogenic / Benign / VUS / Conflicting / not present)."),
    fn=query_clinvar,
    inputs=[IOField("variant_id", "str", "Canonical chrom-pos-ref-alt id"),
            IOField("chrom", "str", "Chromosome", required=False, default=""),
            IOField("pos", "int", "Position", required=False, default=0),
            IOField("ref", "str", "Reference allele", required=False, default=""),
            IOField("alt", "str", "Alternate allele", required=False, default="")],
    outputs=[IOField("clinical_significance", "str", "ClinVar classification"),
             IOField("review_status", "str", "ClinVar review status / star level"),
             IOField("source", "str", "clinvar_eutils | offline_table | not_found")],
    metadata=ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                          requires_network=True, cost_hint="seconds"),
    tags=["variant", "clinical", "annotation", "clinvar"],
)
