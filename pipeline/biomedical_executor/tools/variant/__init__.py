"""v1 variant action space: the fast-lane tools for benign/pathogenic calls.

`build_variant_registry()` returns a populated ToolRegistry. Every tool's `fn` is the
single canonical implementation in `biomedical_executor.tools.biomedical_tools` (the
same module copied into the executor sandbox), so the in-process registry and the
sandbox bundle can never drift. Registering a new model later (SpliceAI, AlphaGenome,
ESM-2, Geneformer) is just adding its wrapper here.
"""

from .. import biomedical_tools as _bundle
from ..registry import ToolRegistry
from .parse_vcf import TOOL as PARSE_VCF
from .score_missense import TOOL as SCORE_MISSENSE
from .query_gnomad import TOOL as QUERY_GNOMAD
from .query_clinvar import TOOL as QUERY_CLINVAR
from .classify_variant import TOOL as CLASSIFY_VARIANT
from .acmg_classify import TOOL as ACMG_CLASSIFY
from .annotate_consequence import TOOL as ANNOTATE_CONSEQUENCE
from .gene_lof_intolerance import TOOL as GENE_LOF_INTOLERANCE
from .acmg_pipeline import TOOL as ACMG_PIPELINE

VARIANT_TOOLS = [PARSE_VCF, SCORE_MISSENSE, QUERY_GNOMAD, QUERY_CLINVAR,
                 CLASSIFY_VARIANT, ACMG_CLASSIFY, ANNOTATE_CONSEQUENCE,
                 GENE_LOF_INTOLERANCE, ACMG_PIPELINE]


def _assert_single_source() -> None:
    """Guard against re-introducing a dual source of truth.

    Every registered variant tool's `fn` must be the exact function object exported by
    the sandbox bundle (`biomedical_tools`). If a wrapper ever defines its own local
    copy of the logic instead of importing it, this fails loudly at import time.
    """
    for tool in VARIANT_TOOLS:
        bundled = getattr(_bundle, tool.name, None)
        if tool.fn is not bundled:
            raise RuntimeError(
                f"Single-source violation: tool '{tool.name}' fn is not "
                f"biomedical_tools.{tool.name}. Import the implementation from the bundle."
            )


_assert_single_source()


def build_variant_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register_all(VARIANT_TOOLS)
    return reg


__all__ = ["build_variant_registry", "VARIANT_TOOLS"]
