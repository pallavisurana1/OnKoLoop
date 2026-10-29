#!/usr/bin/env bash
set -euo pipefail

ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
ONKO_HPC_SITE="${ONKO_HPC_SITE:-}"

case "$ONKO_HPC_SITE" in
  polaris)
    ONKO_HPC_ROOT="${ONKO_HPC_ROOT:-/lus/grand/projects/GeomicVar/onkoloop_tools}"
    ONKOLOOP_ENV_PREFIX="${ONKOLOOP_ENV_PREFIX:-/lus/grand/projects/GeomicVar/envs/onkoloop}"
    ;;
  randi)
    ONKO_HPC_ROOT="${ONKO_HPC_ROOT:-${SCRATCH:-/scratch/$USER}/onkoloop_tools}"
    ONKOLOOP_ENV_PREFIX="${ONKOLOOP_ENV_PREFIX:-$ONKO_HPC_ROOT/envs/onkoloop}"
    ;;
  *)
    echo "Set ONKO_HPC_SITE to 'polaris' or 'randi'." >&2
    return 2 2>/dev/null || exit 2
    ;;
esac

ONKO_DATA_ROOT="${ONKO_DATA_ROOT:-$ONKO_HPC_ROOT/data}"
ONKO_OLLAMA_ROOT="${ONKO_OLLAMA_ROOT:-$ONKO_HPC_ROOT/ollama}"
OLLAMA_MODELS="${OLLAMA_MODELS:-$ONKO_HPC_ROOT/ollama_models}"
BIOEXEC_KG="${BIOEXEC_KG:-$ONKO_DATA_ROOT/kg_subsets/requirements}"
BIOEXEC_KG_EXEC="${BIOEXEC_KG_EXEC:-$ONKO_DATA_ROOT/kg_subsets/executor}"
BIOEXEC_HARMONIZOME="${BIOEXEC_HARMONIZOME:-$ONKO_DATA_ROOT/harmonizome}"
OPTIMUSKG_CACHE_DIR="${OPTIMUSKG_CACHE_DIR:-$ONKO_DATA_ROOT/optimuskg_cache}"
ONKO_OLLAMA_MODEL_TAGS="${ONKO_OLLAMA_MODEL_TAGS:-qwen2.5:32b qwen3:30b-a3b qwen3:32b deepseek-r1:32b gpt-oss:20b gemma3:27b mistral-small3.2:24b nomic-embed-text:latest}"

export ONKOLOOP ONKO_HPC_SITE ONKO_HPC_ROOT ONKOLOOP_ENV_PREFIX ONKO_DATA_ROOT
export ONKO_OLLAMA_ROOT OLLAMA_MODELS BIOEXEC_KG BIOEXEC_KG_EXEC BIOEXEC_HARMONIZOME
export OPTIMUSKG_CACHE_DIR ONKO_OLLAMA_MODEL_TAGS
