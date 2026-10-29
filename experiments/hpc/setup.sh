#!/usr/bin/env bash
# Idempotent first-use setup for local paper analysis on Polaris or UChicago Randi.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/paths.sh"
umask 0002
mkdir -p "$ONKO_HPC_ROOT" "$ONKO_DATA_ROOT" "$ONKO_HPC_ROOT/logs"

if [[ "$ONKO_HPC_SITE" == polaris ]]; then
  module use /soft/modulefiles
  module load "${ONKO_CONDA_MODULE:-conda}"
  if [[ ! -x "$ONKOLOOP_ENV_PREFIX/bin/python" ]]; then
    conda env create -p "$ONKOLOOP_ENV_PREFIX" -f "$ONKOLOOP/environment.yml"
  else
    echo "Python environment already exists: $ONKOLOOP_ENV_PREFIX"
  fi
else
  if ! command -v micromamba >/dev/null 2>&1; then
    MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$ONKO_HPC_ROOT/micromamba}"
    mkdir -p "$MAMBA_ROOT_PREFIX/bin"
    echo "Installing micromamba under $MAMBA_ROOT_PREFIX"
    curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xj -C "$MAMBA_ROOT_PREFIX" bin/micromamba
    export PATH="$MAMBA_ROOT_PREFIX/bin:$PATH"
  fi
  if [[ ! -x "$ONKOLOOP_ENV_PREFIX/bin/python" ]]; then
    micromamba create -y -p "$ONKOLOOP_ENV_PREFIX" -f "$ONKOLOOP/environment.yml"
  else
    echo "Python environment already exists: $ONKOLOOP_ENV_PREFIX"
  fi
fi

PYTHON="$ONKOLOOP_ENV_PREFIX/bin/python"
test -x "$PYTHON" || { echo "Environment creation failed: $PYTHON not found" >&2; exit 1; }
"$PYTHON" -m pip install -e "$ONKOLOOP/generator"
if [[ "${HPC_INSTALL_AIRLLM:-0}" == 1 ]]; then
  "$PYTHON" -m pip install -e "$ONKOLOOP/generator[airllm]"
fi

export PATH="$ONKO_OLLAMA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$ONKO_OLLAMA_ROOT/lib/ollama:${LD_LIBRARY_PATH:-}"
export OLLAMA_MODELS
export ONKO_OLLAMA_ROOT OLLAMA_MODELS
export ONKO_OLLAMA_MODEL_TAGS
bash "$ONKOLOOP/experiments/polaris/setup_ollama.sh"

export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$BIOEXEC_HARMONIZOME"
"$PYTHON" -m biomedical_executor.coscientist.harmonizome mirror \
  --root "$BIOEXEC_HARMONIZOME" --profile cancer \
  --workers "${HARMONIZOME_WORKERS:-4}"
"$PYTHON" -m biomedical_executor.coscientist.harmonizome status \
  --root "$BIOEXEC_HARMONIZOME"

echo
echo "Software, Ollama, model weights, and Harmonizome are staged."
echo "Submitting the OptimusKG download/subset build now."
bash "$SCRIPT_DIR/submit_kg.sh"
echo "After that job finishes, run: bash $SCRIPT_DIR/check.sh"
