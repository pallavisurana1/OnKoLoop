"""LLM access shim — the swappable 'brain'.

Resolution order, so this package runs both *inside* the Academy fork and
*standalone* on a DGX Spark:

  1. Academy's own `llm.query_llm` (reuses your LLM_CONFIG: ollama / alcf / openrouter).
  2. A direct Ollama call to http://localhost:11434  (the DGX Spark default).
  3. A deterministic offline stub, enabled with BIOEXEC_FAKE_LLM=1, used for
     CI / unit tests so the pipeline can be exercised with no model running.

Sovereignty note: nothing here is hosted. On the Spark you run a local model
(e.g. `ollama run llama3.1`); option (1) lets you flip to ALCF Sophia/Metis vLLM
with a one-line config change and zero code change here.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional

__all__ = ["query_llm", "llm_available"]


def _academy_query(prompt: str, temperature: float) -> Optional[str]:
    try:
        from llm import query_llm as academy_query_llm  # type: ignore
    except Exception:
        try:
            from agentic_lab_academy.llm import query_llm as academy_query_llm  # type: ignore
        except Exception:
            return None
    try:
        return academy_query_llm(prompt, temperature=temperature)
    except Exception:
        return None


def _ollama_query(prompt: str, temperature: float) -> Optional[str]:
    try:
        import requests  # type: ignore
    except Exception:
        return None
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
    model = os.environ.get("BIOEXEC_OLLAMA_MODEL", "llama3.1")
    try:
        r = requests.post(
            url,
            json={"model": model, "prompt": prompt,
                  "temperature": temperature, "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception:
        return None


def _fake_query(prompt: str) -> str:
    """Deterministic stub. Recognizes the two structured asks in this package:
    (a) tool retrieval -> return JSON indices; (b) per-variant synthesis ->
    return a short ACMG-style paragraph. Everything else -> echo a stub.
    This lets `--no-llm` exercise the full control flow with no model.
    """
    if "Return ONLY a JSON list of integer indices" in prompt:
        # Select every catalog index the prompt shows (small v1 registry).
        idxs = sorted({int(m) for m in re.findall(r"^\s*\[(\d+)\]", prompt, re.M)})
        return json.dumps(idxs)
    if "ACMG" in prompt and "Variant evidence:" in prompt:
        return (
            "Classification: Uncertain significance (VUS). "
            "[fake-llm] Synthesis stub: evidence summarized deterministically for "
            "pipeline testing; replace with a real local model on the Spark."
        )
    return "[fake-llm stub response]"


def llm_available() -> bool:
    """True if some real backend is reachable (not the fake stub)."""
    if os.environ.get("BIOEXEC_FAKE_LLM") == "1":
        return False
    return _academy_query("ping", 0.0) is not None or _ollama_query("ping", 0.0) is not None


def query_llm(prompt: str, temperature: float = 0.2) -> str:
    """Single entrypoint used by every agent in this package."""
    if os.environ.get("BIOEXEC_FAKE_LLM") == "1":
        return _fake_query(prompt)
    out = _academy_query(prompt, temperature)
    if out is not None:
        return out
    out = _ollama_query(prompt, temperature)
    if out is not None:
        return out
    # No backend reachable -> fall back to the deterministic stub rather than
    # crashing, so a demo still completes. Warn via stderr.
    import sys
    print("[llm_shim] WARNING: no LLM backend reachable; using offline stub.",
          file=sys.stderr)
    return _fake_query(prompt)
