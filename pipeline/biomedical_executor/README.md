# biomedical_executor

This file described an earlier phase of the project (`executor_agents.py` /
`solve_clinvar.py`, a hardcoded variant-classification path). Both files have
been deleted — see `docs/system_overview.md` for why — and superseded by the
real agent loop in `loop/` plus the coscientist pipeline in `coscientist/`.

**For the current system, setup, and how to run it: see the top-level
[`README.md`](../README.md).**

Still-relevant reference material from the earlier phase:
- `tools/contract.py`, `tools/registry.py`, `tools/retriever.py`, `tools/variant/` —
  kept; still the tool layer the current loop composes over.
