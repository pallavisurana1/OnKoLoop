"""biomedical_executor — a tool-registry + executor layer for agentic_lab_academy.

Adds the parts Academy doesn't have yet (per the project proposal): a curated,
HPC-aware Tool registry with prompt-based retrieval, the v1 variant tool zoo,
and an agent loop that *composes vetted tools* to answer the benign/pathogenic
("clinvar") prompt end-to-end.
"""

from .tools import Tool, IOField, ToolMetadata, ExecMode, ToolRegistry, retrieve_tools
from .tools.variant import build_variant_registry

__all__ = [
    "Tool", "IOField", "ToolMetadata", "ExecMode", "ToolRegistry", "retrieve_tools",
    "build_variant_registry",
]
