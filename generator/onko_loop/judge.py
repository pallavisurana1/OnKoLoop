"""One fixed critic model, distinct from hypothesis generation by default."""
from __future__ import annotations

import os
from typing import Any

import requests

from .llm import LLMError, OllamaLLM, make_llm

RUBRIC_VERSION = "comparison-card-v2"


def _identity(provider: str, model: str) -> tuple[str, str]:
    provider = "litellm" if provider in {"openai", "gemini", "claude"} else provider
    name = model.strip()
    if provider == "ollama":
        name = name.removesuffix(":latest")
    return provider, name


def generation_models(cfg: dict[str, Any]) -> set[tuple[str, str]]:
    """General and bio roles propose hypotheses; extraction/evidence roles are separate."""
    provider = cfg.get("provider", "ollama")
    prefix = "local" if provider == "ollama" else "remote"
    models = cfg.get("models", {})
    return {_identity(provider, str(models[f"{prefix}_{role}"]))
            for role in ("general", "bio") if models.get(f"{prefix}_{role}")}


def _available_judge(cfg: dict[str, Any], excluded: set[tuple[str, str]], settings: dict[str, Any]) -> str:
    host = OllamaLLM(cfg).host
    try:
        response = requests.get(f"{host}/api/tags", timeout=10)
        response.raise_for_status()
        rows = response.json().get("models", [])
    except Exception as exc:
        raise LLMError(f"Cannot select a separate judge: Ollama model discovery failed ({type(exc).__name__}). "
                       "Start Ollama or set judge.model explicitly.") from exc
    # Different tags pointing at the same weights do not make an independent judge.
    excluded_digests = {row.get("digest") for row in rows
                        if _identity("ollama", str(row.get("name", ""))) in excluded and row.get("digest")}
    available = []
    for row in rows:
        name = str(row.get("name") or row.get("model") or "")
        capabilities = row.get("capabilities")
        if (not name or "embed" in name.lower()
                or (capabilities is not None and "completion" not in capabilities)
                or _identity("ollama", name) in excluded
                or row.get("digest") in excluded_digests):
            continue
        available.append(name)
    preferred = settings.get("preferred_models", ["deepseek-r1:8b", "deepseek-r1:14b"])
    for candidate in preferred:
        for name in available:
            if _identity("ollama", name) == _identity("ollama", str(candidate)):
                return name
    if available:
        return sorted(available)[0]
    raise LLMError("No separate Ollama completion model is installed. Install another model or configure "
                   "judge.provider/judge.model for a different LLM; self-judging is not used silently.")


def make_judge(cfg: dict[str, Any], fallback=None):
    settings = dict(cfg.get("judge") or {})
    provider = os.getenv("ONKO_LOOP_JUDGE_PROVIDER") or settings.get("provider", "ollama")
    model = os.getenv("ONKO_LOOP_JUDGE_MODEL") or settings.get("model", "auto")
    if cfg.get("provider") == "mock" and not os.getenv("ONKO_LOOP_JUDGE_MODEL"):
        return fallback or make_llm({"provider": "mock"}), {
            "provider": "mock", "model": "mock", "rubric_version": RUBRIC_VERSION}
    if provider not in {"ollama", "litellm", "mock"}:
        raise ValueError(f"Unsupported judge provider: {provider}")
    excluded = generation_models(cfg) | {tuple(item) for item in cfg.get("_judge_excluded_models", [])}
    selection = "explicit"
    if model == "auto":
        if provider != "ollama":
            raise ValueError("Automatic judge discovery supports Ollama; set judge.model for hosted providers.")
        model = _available_judge(cfg, excluded, settings)
        selection = "auto_available"
    if not model:
        raise ValueError("Set judge.model or use 'auto' for an installed Ollama alternative.")
    if provider == "litellm" and "/" not in model and cfg.get("litellm", {}).get("api_base"):
        model = f"openai/{model}"
    distinct = _identity(provider, model) not in excluded
    if not distinct and not settings.get("allow_self_judging", False):
        raise ValueError(f"Judge {model!r} is also a hypothesis-generation model. "
                         "Choose another judge or use judge.model='auto'.")
    # Share the usage ledger, but isolate routing and generation settings.
    judge_cfg = dict(cfg)
    judge_cfg["provider"] = provider
    judge_cfg["models"] = {f"{prefix}_{role}": model
                           for prefix in ("local", "remote")
                           for role in ("general", "reasoning", "bio", "fast")}
    judge_cfg["litellm"] = {**cfg.get("litellm", {}), **settings.get("litellm", {}), "temperature": 0}
    judge_cfg["ollama"] = {**cfg.get("ollama", {}), **settings.get("ollama", {}), "temperature": 0}
    return make_llm(judge_cfg), {"provider": provider, "model": model,
                                 "rubric_version": RUBRIC_VERSION, "selection": selection,
                                 "distinct_from_generators": distinct}
