"""Expression tools — Tool wrappers (schema/metadata only).

Second capability in the registry after variants, and the reason the system can claim to be
general rather than variant-shaped: the loop, the retriever and the Coder prompt did not
change at all to accommodate it. A new domain is a new set of `Tool` objects.

Implementations live once in ``biomedical_executor.tools.expression_tools``, which is also
the sandbox bundle — generated code does ``from expression_tools import gtex_profiles, ...``
exactly as variant code does ``from biomedical_tools import parse_vcf, ...``.

These are P3 tier-1 frozen tools: validated against genes with textbook-known behaviour in
`test_expression.py` (33/33). The Coder composes them; it must not reimplement the parsing or
the statistics, because a re-derived tissue-specificity index is a different number each run.
"""
from __future__ import annotations

from ..contract import Tool, IOField, ToolMetadata, ExecMode
from ..registry import ToolRegistry
from ..expression_tools import (gtex_profiles, hpa_profiles, concordance, summarize,
                                tau_index)

_LOCAL_FAST = ToolMetadata(machine="local", exec_mode=ExecMode.FAST,
                           requires_network=False, cost_hint="seconds")

GTEX_PROFILES = Tool(
    name="gtex_profiles",
    description=("Profile genes across 54 normal human tissues from the GTEx v8 median-TPM "
                 "GCT file. Returns a GeneProfile per gene with tau (tissue-specificity "
                 "index), max tissue, top tissues, testis rank and a classification of "
                 "tissue_restricted | intermediate | ubiquitous. Use this to decide whether a "
                 "gene is tissue-restricted in NORMAL tissue."),
    fn=gtex_profiles,
    inputs=[
        IOField("path", "str", "Path to the staged GTEx median-TPM .gct.gz file"),
        IOField("genes", "list", "Gene symbols (or unversioned ENSG ids) to profile"),
    ],
    outputs=[IOField("<gene symbol>", "GeneProfile",
                     "The return IS the mapping — there is no wrapper key. Keys are the gene "
                     "symbols you asked for; values are GeneProfile OBJECTS with attributes "
                     "(.tau, .classification, .max_tissue, .max_tpm, .found, "
                     ".testis_restricted), not dicts. Pass the whole mapping to summarize().")],
    metadata=_LOCAL_FAST,
    tags=["expression", "tissue", "gtex", "specificity", "normal-tissue"],
)

HPA_PROFILES = Tool(
    name="hpa_profiles",
    description=("Same profiling from the Human Protein Atlas consensus tissue TSV (inside "
                 "its .zip). An INDEPENDENT second source — run it alongside gtex_profiles "
                 "and compare, rather than trusting a single source."),
    fn=hpa_profiles,
    inputs=[
        IOField("path", "str", "Path to the staged rna_tissue_consensus.tsv.zip"),
        IOField("genes", "list", "Gene symbols to profile"),
    ],
    outputs=[IOField("<gene symbol>", "GeneProfile",
                     "Same shape as gtex_profiles: the return IS the mapping, values are "
                     "GeneProfile objects. ONLY call this if the HPA .tsv.zip is listed among "
                     "your working-directory files — it is not always staged.")],
    metadata=_LOCAL_FAST,
    tags=["expression", "tissue", "hpa", "specificity", "normal-tissue"],
)

CONCORDANCE = Tool(
    name="concordance",
    description=("Compare two profile dicts from different sources and report per-gene "
                 "agreement plus an overall agreement_rate. One source calling a gene "
                 "restricted is a hypothesis; two independent sources agreeing is evidence."),
    fn=concordance,
    inputs=[
        IOField("a", "dict", "profiles from source A (e.g. gtex_profiles output)"),
        IOField("b", "dict", "profiles from source B (e.g. hpa_profiles output)"),
    ],
    # Declared as the ACTUAL top-level keys. Declaring a wrapper that does not exist is how
    # a Coder ends up writing summarize(gt)["metrics"] and dying on a KeyError.
    outputs=[IOField("n_genes", "int", "genes compared"),
             IOField("n_comparable", "int", "genes found in BOTH sources"),
             IOField("n_agree", "int", "genes both sources classify identically"),
             IOField("agreement_rate", "float", "n_agree / n_comparable, or None"),
             IOField("per_gene", "list", "per-gene rows: gene, gtex, hpa, gtex_tau, hpa_tau, agree")],
    metadata=_LOCAL_FAST,
    tags=["expression", "concordance", "cross-source", "validation"],
)

SUMMARIZE = Tool(
    name="summarize",
    description=("Aggregate a profile dict into the structured metrics a judge reads: "
                 "n_found, n_tissue_restricted, n_ubiquitous, n_testis_restricted, mean_tau "
                 "and per_gene detail. Emit THIS, not prose — prose drifts from its data."),
    fn=summarize,
    inputs=[IOField("profiles", "dict", "gene symbol -> GeneProfile")],
    # These ARE the top-level keys of the returned dict. There is NO "metrics" wrapper —
    # a real model wrote summarize(gt)["metrics"] against the old declaration and crashed.
    outputs=[IOField("n_requested", "int", "genes asked for"),
             IOField("n_found", "int", "genes present in the source"),
             IOField("n_tissue_restricted", "int", "genes with tau >= 0.85"),
             IOField("n_ubiquitous", "int", "genes with tau <= 0.50"),
             IOField("n_testis_restricted", "int", "restricted AND peaking in testis"),
             IOField("mean_tau", "float", "mean tau over found genes, or None"),
             IOField("per_gene", "dict", "gene symbol -> {tau, classification, max_tissue, "
                                         "max_tpm, found, testis_restricted}")],
    metadata=_LOCAL_FAST,
    tags=["expression", "metrics", "summary"],
)

TAU_INDEX = Tool(
    name="tau_index",
    description=("Tissue-specificity index over a vector of per-tissue expression values. "
                 "0 = expressed everywhere, 1 = expressed in a single tissue. Computed on "
                 "log2(1+x) by convention; do not reimplement this on raw values."),
    fn=tau_index,
    inputs=[IOField("values", "list", "per-tissue expression values")],
    outputs=[IOField("tau", "float", "specificity index in [0,1]")],
    metadata=_LOCAL_FAST,
    tags=["expression", "specificity", "statistic"],
)

EXPRESSION_TOOLS = [GTEX_PROFILES, HPA_PROFILES, CONCORDANCE, SUMMARIZE, TAU_INDEX]


def build_expression_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register_all(EXPRESSION_TOOLS)
    return reg


__all__ = ["build_expression_registry", "EXPRESSION_TOOLS",
           "GTEX_PROFILES", "HPA_PROFILES", "CONCORDANCE", "SUMMARIZE", "TAU_INDEX"]
