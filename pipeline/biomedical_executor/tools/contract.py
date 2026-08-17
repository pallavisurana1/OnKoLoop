"""Tool contract — the shared data structure every tool in the registry must follow.

A Tool is a registered capability: a Python function with a name, a description,
typed inputs/outputs, and metadata about how/where it runs. The registry holds all
registered tools; the retriever picks the relevant ones for a task; the Coder agent
reads their descriptions and writes code that implements their logic.

Why a typed contract?
- The LLM (retriever step) can read a tool description and decide if it's relevant.
- The Coder agent gets clear input/output shapes so it generates correct code.
- The metadata tells the executor whether a tool runs instantly on the current machine
  or needs to be submitted as an HPC job on Polaris.

Adding a new model (e.g. AlphaGenome, Geneformer, ESM-2) means registering a new
Tool here — the agent loop itself does not change.

This module uses stdlib only so it can be imported on any machine (including HPC
login nodes) without installing extra packages.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Callable, Optional


class ExecMode(str, Enum):
    """How quickly a tool can return a result, which determines how it gets scheduled.

    FAST  — runs in seconds, right now on this machine (database lookups, parsers,
            small models already loaded in memory). No job submission needed.
    WARM  — runs in seconds but only on a GPU server that's already running the model
            (e.g. a vLLM server on a Polaris A100 node). Needs that server to be up.
    BATCH — takes minutes to hours; submitted as an HPC job (qsub on Polaris).
            Examples: AlphaFold structure prediction, large genome sweeps.

    All v1 variant tools (parse, ClinVar, gnomAD, AlphaMissense) are FAST.
    """

    FAST = "fast"
    WARM = "warm"
    BATCH = "batch"


@dataclass(slots=True)
class IOField:
    """One typed field in a tool's input or output schema."""

    name: str
    type: str                      # "str" | "int" | "float" | "bool" | "list" | "dict"
    description: str
    required: bool = True
    default: Any = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolMetadata:
    """Where and how a tool runs — used by the executor to schedule it correctly."""

    machine: str = "local"          # which machine this tool runs on: "local" | "polaris" | "sophia" | "spark"
    exec_mode: ExecMode = ExecMode.FAST
    container: Optional[str] = None        # path to a Singularity/Apptainer container image, if needed
    weights_path: Optional[str] = None     # path to model weight files on disk, if any
    requires_network: bool = False         # True if the tool makes live API calls (ClinVar, gnomAD, Ensembl)
    cost_hint: str = "seconds"             # rough runtime: "seconds" | "minutes" | "hours"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["exec_mode"] = self.exec_mode.value
        return d


@dataclass(slots=True)
class Tool:
    """A single registered capability: a Python function plus its description and schema.

    `fn` is the actual callable. It accepts keyword arguments matching `inputs`
    and returns a dict matching `outputs`. The schema (inputs/outputs as typed
    fields) is what lets the Coder agent write correct code to use the tool,
    and what lets the retriever explain the tool to the LLM in plain text.
    """

    name: str
    description: str
    fn: Callable[..., dict[str, Any]]
    inputs: list[IOField] = field(default_factory=list)
    outputs: list[IOField] = field(default_factory=list)
    metadata: ToolMetadata = field(default_factory=ToolMetadata)
    tags: list[str] = field(default_factory=list)   # e.g. ["variant", "missense"]

    # ----- validation -------------------------------------------------------
    def validate_inputs(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Check required fields are present, fill defaults. Returns clean kwargs."""
        clean: dict[str, Any] = {}
        for f in self.inputs:
            if f.name in payload:
                clean[f.name] = payload[f.name]
            elif f.required:
                raise ValueError(
                    f"Tool '{self.name}' missing required input '{f.name}' "
                    f"({f.description})"
                )
            else:
                clean[f.name] = f.default
        return clean

    def __call__(self, **payload: Any) -> dict[str, Any]:
        clean = self.validate_inputs(payload)
        return self.fn(**clean)

    # ----- description shown to the LLM during tool selection and code writing ----
    def catalog_entry(self, index: int) -> str:
        """Format this tool as a numbered text block readable by both humans and the LLM."""
        ins = ", ".join(f"{f.name}:{f.type}" for f in self.inputs) or "(none)"
        outs = ", ".join(f"{f.name}:{f.type}" for f in self.outputs) or "(none)"
        md = self.metadata
        return (
            f"[{index}] {self.name}\n"
            f"    desc:   {self.description}\n"
            f"    inputs: {ins}\n"
            f"    outputs:{outs}\n"
            f"    runs:   {md.machine} / {md.exec_mode.value} "
            f"({md.cost_hint}{', network' if md.requires_network else ''})\n"
            f"    tags:   {', '.join(self.tags) or '-'}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputs": [f.to_dict() for f in self.inputs],
            "outputs": [f.to_dict() for f in self.outputs],
            "metadata": self.metadata.to_dict(),
            "tags": self.tags,
        }


__all__ = ["Tool", "IOField", "ToolMetadata", "ExecMode"]
