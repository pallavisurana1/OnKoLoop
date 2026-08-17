"""ToolRegistry — the list of capabilities the agent is allowed to use.

A simple container for Tool objects with two jobs:
  1. Register, list, and look up tools by name.
  2. Produce a numbered text "catalog" that gets shown to the LLM so it can
     decide which tools are relevant for a given task.

This is independent of the LLM — it's just a data structure. That means it's
easy to test and can be reused in a UI, a benchmark harness, or any other context.

When the registry is small (say, 10–20 tools) the entire catalog fits in the LLM's
context window, so the retriever just shows everything and asks the LLM to pick.
If the registry grows very large, the catalog() call could be swapped for a
vector-similarity search (tools stored as embeddings, query matched by meaning).
The registry itself wouldn't need to change — only the retrieval step.
"""

from __future__ import annotations

from typing import Iterable

from .contract import Tool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered")
        self._tools[tool.name] = tool

    def register_all(self, tools: Iterable[Tool]) -> None:
        for t in tools:
            self.register(t)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool '{name}'. Registered: {list(self._tools)}")
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    # ----- catalog for retrieval -------------------------------------------
    def catalog(self) -> str:
        """Return a numbered text listing of all tools, formatted for the LLM to read.

        Each entry shows the tool's name, description, input/output types, and where
        it runs. The retriever sends this to the LLM with the task and asks it to
        pick which tools are relevant.
        """
        return "\n".join(
            tool.catalog_entry(i) for i, tool in enumerate(self.all())
        )

    def by_index(self, index: int) -> Tool:
        return self.all()[index]


__all__ = ["ToolRegistry"]
