from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

DEFAULT_CONFIG: Dict[str, Any] = {
    "project_name": "biology_onko_loop",
    "provider": "ollama",  # ollama | litellm | mock
    "model_profile": "local_open_weight",  # local_open_weight | local_nvidia_nemotron | api_best_available | dry_run
    "internet": True,
    "mode": "paper_data",  # paper_only | data_only | paper_data
    "models": {
        "local_general": "qwen3:14b",
        "local_reasoning": "deepseek-r1:14b",
        "local_bio": "hf.co/bartowski/OpenBioLLM-Llama3-8B-GGUF:Q4_K_M",
        "local_fast": "llama3.2:3b",
        "embedding": "nomic-embed-text",
        "nemotron_general": "nemotron-3-nano:4b",
        "nemotron_reasoning": "nemotron-cascade-2:latest",
        "nemotron_bio": "nemotron-3-nano:30b",
        "nemotron_fast": "nemotron-3-nano:4b",
        "remote_general": "gemini/gemini-1.5-flash",
        "remote_reasoning": "openai/gpt-4o",
        "remote_bio": "anthropic/claude-3-5-sonnet-20241022",
    },
    "model_profiles": {
        "local_open_weight": {
            "provider": "ollama",
            "description": "No API costs; uses local Ollama/open-weight models whose weights can be periodically refreshed.",
        },
        "local_nvidia_nemotron": {
            "provider": "ollama",
            "description": "No API costs; NVIDIA Nemotron-family Ollama models for DGX Spark/GB10 and other NVIDIA local systems.",
            "model_aliases": {
                "local_general": "nemotron_general",
                "local_reasoning": "nemotron_reasoning",
                "local_bio": "nemotron_bio",
                "local_fast": "nemotron_fast"
            }
        },
        "api_best_available": {
            "provider": "litellm",
            "description": "Optional API router for OpenAI, Gemini, Claude, and similar providers. Provider pricing/free tiers are external and can change.",
        },
        "dry_run": {
            "provider": "mock",
            "description": "Deterministic test mode with no model calls.",
        },
    },
    "agents": [
        {"name": "PI Mentor", "domain": "integrative biology", "perspective": "research-program framing and strongest hypothesis selection"},
        {"name": "Molecular Biologist", "domain": "molecular biology", "perspective": "genes, regulation, pathways, wet-lab validation"},
        {"name": "Biochemist", "domain": "biochemistry", "perspective": "enzymes, binding, metabolites, chemical mechanisms"},
        {"name": "Biophysicist", "domain": "biophysics", "perspective": "structure, energetics, conformational states, physical constraints"},
        {"name": "Computational Biologist", "domain": "computational biology", "perspective": "omics integration, models, datasets, perturbation evidence"},
        {"name": "Critical Reviewer", "domain": "peer review", "perspective": "controls, confounders, overclaims, rejection risks"},
    ],
    "agent_selection": {
        "mode": "auto",  # auto | fixed
        "min_agents": 4,
        "max_agents": 6,
        "always_include": ["Cancer Biologist", "Clinical Translational Expert", "Computational Biologist", "Critical Reviewer"],
    },
    "agent_catalog": [
        {"name": "PI Mentor", "domain": "integrative biology", "perspective": "research-program framing, novelty, synthesis, and strongest hypothesis selection"},
        {"name": "Cancer Biologist", "domain": "cancer biology", "perspective": "tumor biology, oncogenic signaling, cancer hallmarks, subtype-specific mechanisms"},
        {"name": "Molecular Biologist", "domain": "molecular biology", "perspective": "genes, regulation, pathways, perturbations, and wet-lab validation"},
        {"name": "Genomics Expert", "domain": "genomics and transcriptomics", "perspective": "mutations, copy number, expression, epigenomics, single-cell and bulk omics"},
        {"name": "Immunology Expert", "domain": "immunology", "perspective": "immune microenvironment, antigen presentation, inflammation, immune escape"},
        {"name": "Computational Biologist", "domain": "computational biology", "perspective": "omics integration, causal models, validation datasets, and statistical confounders"},
        {"name": "Systems Biologist", "domain": "systems biology", "perspective": "network effects, pathway crosstalk, feedback, robustness, and emergent behavior"},
        {"name": "Biochemist", "domain": "biochemistry", "perspective": "enzymes, binding, metabolites, post-translational regulation, and chemical mechanisms"},
        {"name": "Biophysicist", "domain": "biophysics", "perspective": "structure, energetics, conformational states, spatial organization, and physical constraints"},
        {"name": "Cell Biologist", "domain": "cell biology", "perspective": "cell states, organelles, morphology, trafficking, stress responses, and phenotypes"},
        {"name": "Clinical Translational Expert", "domain": "translational biology", "perspective": "clinical cohorts, biomarkers, patient stratification, therapeutic hypotheses"},
        {"name": "Critical Reviewer", "domain": "peer review", "perspective": "controls, confounders, overclaims, alternate explanations, and rejection risks"},
    ],
    "retrieval": {
        "chunk_words": 320,
        "overlap_words": 60,
        "top_k": 8,
        "fusion": "rrf",
        "rrf_k": 60,
        # Empty means use the existing LLM embedding endpoint when available.
        # Set an explicit local model to enable sentence-transformers retrieval.
        "embedding_model": "",
        "embedding_query_model": "",
        "embedding_device": "",
        "embedding_cache": "",
        "embedding_batch_size": 32,
    },
    "pubmed": {"enabled": True, "max_results": 5},
    "harmonizome": {"enabled": True},
    "claim_ledger": {
        "max_claims": 14,
        # Bounded, independent Europe PMC checks for substantive paper/discussion claims.
        # Queries are outbound transmissions and therefore require pubmed.enabled=true.
        "literature_claim_limit": 14,
        "classify_literature": True,
    },
    # Semantic Scholar recommendations of papers near the source paper (see semantic_scholar.py).
    # Enabled for related-paper discovery: source titles are sent to api.semanticscholar.org. The "recent" pool is the
    # only useful one for biomedical papers ("all-cs" is computer science only).
    "semantic_scholar": {
        "enabled": True,
        "max_results": 20,
        "pool": "recent",
        "min_title_similarity": 0.6,
        "max_per_claim": 3,
        "max_per_card": 3,
    },
    "ollama": {
        "generate_timeout": 2400,
        "embed_timeout": 600,
        # num_ctx is a floor: OllamaLLM.generate grows it per request (up to max_num_ctx)
        # when the assembled prompt would not fit, instead of letting Ollama truncate
        # the paper context silently — the main confabulation trigger for small models.
        "num_ctx": 8192,
        "max_num_ctx": 32768,
        "num_predict": 4096,
        "temperature": 0.25,
        "endpoint": "chat",
        # Grammar-constrained JSON output; strongly recommended with small local models.
        "force_json": True,
    },
    "runtime": {
        "continue_on_agent_error": True,
        "save_raw_llm": True,
        # On unusable critic output: "fail" raises instead of silently zero-scoring.
        "critic_fallback": "fail",
        "paper_context_chars": 16000,
        "data_context_chars": 8000,
        "evidence_prompt_chars": 4500,
    },
    "analysis": {
        "script_timeout": 120,
    },
    "judge": {"provider": "ollama", "model": "auto"},
    "scoring_weights": {
        "novelty": 0.18,
        "feasibility": 0.16,
        "support": 0.22,
        "falsifiability": 0.18,
        "specificity": 0.16,
        "risk_inverse": 0.10,
    },
    "limits": {"max_web_results": 5, "max_hypotheses_per_agent": 2},
}


def load_config(path: str | None = None) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        user = json.loads(Path(path).read_text())
        cfg = deep_update(cfg, user)
    profile = os.getenv("ONKO_LOOP_MODEL_PROFILE") or cfg.get("model_profile")
    if profile:
        profiles = cfg.get("model_profiles", {})
        if profile not in profiles:
            raise ValueError(f"Unknown model_profile: {profile}")
        apply_model_profile(cfg, profile)
    env_provider = os.getenv("ONKO_LOOP_PROVIDER")
    if env_provider:
        cfg["provider"] = env_provider
    env_internet = os.getenv("ONKO_LOOP_INTERNET")
    if env_internet is not None:
        cfg["internet"] = env_internet.lower() in {"1", "true", "yes", "on"}
    return cfg


def get_agent_catalog() -> list[Dict[str, str]]:
    """Return a copy of the default expert catalog for customization."""
    return json.loads(json.dumps(DEFAULT_CONFIG["agent_catalog"]))


def apply_model_profile(cfg: Dict[str, Any], profile: str) -> Dict[str, Any]:
    profiles = cfg.get("model_profiles", {})
    if profile not in profiles:
        raise ValueError(f"Unknown model_profile: {profile}")
    cfg["model_profile"] = profile
    cfg["provider"] = profiles[profile].get("provider", cfg.get("provider"))
    aliases = profiles[profile].get("model_aliases", {})
    for target, source in aliases.items():
        if cfg.get("models", {}).get(source):
            cfg["models"][target] = cfg["models"][source]
    return cfg


def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def public_api_enabled(cfg: Dict[str, Any], service: str | None = None) -> bool:
    """Online by default; explicit offline runs and mock providers never retrieve remotely."""
    if cfg.get("provider") == "mock" or not cfg.get("_internet_enabled", cfg.get("internet", True)):
        return False
    if service == "harmonizome" and os.environ.get("BIOEXEC_HARMONIZOME_ONLINE", "1").strip().lower() not in {"1", "true", "yes", "on"}:
        return False
    return service is None or bool((cfg.get(service) or {}).get("enabled", True))
