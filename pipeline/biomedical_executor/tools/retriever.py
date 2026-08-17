"""Tool retrieval — pick the right tools from the registry for a given task.

How it works:
    The LLM is shown the full catalog of registered tools and the task description,
    and asked to return the index numbers of the tools that are relevant. No keyword
    matching, no vector similarity — just asking the LLM to read and choose.

Why this approach:
    With a small registry (say, 10–15 tools) the whole catalog fits in the prompt,
    so there's no need for embedding-based search. This is simpler, more transparent,
    and works well at this scale.

Scale path:
    If the registry grows to hundreds of tools, swap only retrieve_tools / retrieve_tools_async
    for an embedding-based lookup (encode each tool description as a vector, find the
    closest ones to the task). The Tool contract and registry don't change.
"""

from __future__ import annotations

import json
import re

from ..llm_shim import query_llm
from .contract import Tool
from .registry import ToolRegistry

_RETRIEVAL_PROMPT = """You are the tool-retrieval step of a biomedical executor agent.

TASK:
{task}

AVAILABLE TOOLS (catalog):
{catalog}

Select every tool that is useful for the TASK. Prefer recall: include a tool if
it might plausibly be needed. Return ONLY a JSON list of integer indices, e.g.
[0, 2, 3]. No prose.
"""


def _parse_indices(text: str, n_tools: int) -> list[int]:
    # Try strict JSON first, then fall back to grabbing any integers.
    try:
        data = json.loads(text.strip())
        if isinstance(data, list):
            idxs = [int(x) for x in data]
        else:
            raise ValueError
    except Exception:
        idxs = [int(x) for x in re.findall(r"\d+", text)]
    # de-dup, clamp to valid range, preserve order
    seen: set[int] = set()
    out: list[int] = []
    for i in idxs:
        if 0 <= i < n_tools and i not in seen:
            seen.add(i)
            out.append(i)
    return out


def retrieve_tools(
    task: str,
    registry: ToolRegistry,
    temperature: float = 0.0,
) -> list[Tool]:
    """Return the subset of registry tools the LLM judges relevant to `task`."""
    if len(registry) == 0:
        return []
    prompt = _RETRIEVAL_PROMPT.format(task=task, catalog=registry.catalog())
    raw = query_llm(prompt, temperature=temperature)
    idxs = _parse_indices(raw, len(registry))
    if not idxs:
        # Safety net: if parsing yielded nothing, expose the whole small catalog
        # rather than starving the planner.
        return registry.all()
    return [registry.by_index(i) for i in idxs]


async def retrieve_tools_async(
    task: str,
    registry: ToolRegistry,
    llm_fn,
    temperature: float = 0.0,
) -> list[Tool]:
    """Async version — llm_fn is an awaitable (str) -> str coroutine.

    Pass in a closure over loop.llm.complete_async so retrieval uses the same
    backend (stub / openrouter / argo) as the rest of the run.
    """
    if len(registry) == 0:
        return []
    prompt = _RETRIEVAL_PROMPT.format(task=task, catalog=registry.catalog())
    raw = await llm_fn(prompt)
    idxs = _parse_indices(raw, len(registry))
    if not idxs:
        return registry.all()
    return [registry.by_index(i) for i in idxs]


__all__ = ["retrieve_tools", "retrieve_tools_async"]
