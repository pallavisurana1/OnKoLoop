#!/usr/bin/env bash
# Readiness-check and submit one local-model paper run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/paths.sh"
PAPER="${PAPER:-}"
: "${PAPER:?Set PAPER to an absolute path to the manuscript PDF or text file}"
test -s "$PAPER" || { echo "Paper is missing or empty: $PAPER" >&2; exit 1; }
MODEL_KEY="${MODEL_KEY:-qwen2.5-32b-ollama}"
case "$MODEL_KEY" in
  qwen2.5-32b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-qwen2.5:32b}" ;;
  qwen3-30b-a3b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-qwen3:30b-a3b}" ;;
  qwen3-32b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-qwen3:32b}" ;;
  deepseek-r1-32b-dgx) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-deepseek-r1:32b}" ;;
  gpt-oss-20b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-gpt-oss:20b}" ;;
  gpt-oss-120b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-gpt-oss:120b}"; DEFAULT_NGPUS=2 ;;
  gemma3-27b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-gemma3:27b}" ;;
  gemma4-31b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-gemma4:31b}"; DEFAULT_NGPUS=1 ;;
  gemma4-26b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-gemma4:26b}"; DEFAULT_NGPUS=1 ;;
  mistral-small32-24b-ollama) OLLAMA_MODEL_TAG="${OLLAMA_MODEL_TAG:-mistral-small3.2:24b}" ;;
  *) echo "Unsupported local model key: $MODEL_KEY" >&2; exit 2 ;;
esac
DEFAULT_NGPUS="${DEFAULT_NGPUS:-1}"
ONKO_NGPUS="${ONKO_NGPUS:-$DEFAULT_NGPUS}"
export PAPER MODEL_KEY OLLAMA_MODEL_TAG
if [[ "$ONKO_HPC_SITE" == randi && "${ONKO_AUTO_GPU_PARTITION:-0}" == 1 ]]; then
  GPU_PARTITION_ARGS=()
  if [[ -n "${ONKO_AUTO_GPU_PARTITIONS:-}" ]]; then
    GPU_PARTITION_ARGS+=(--partitions "$ONKO_AUTO_GPU_PARTITIONS")
  fi
  ONKO_SLURM_PARTITION="$(
    python3 "$ONKOLOOP/experiments/cri/slurm_gpus.py" choose \
      --gpus "$ONKO_NGPUS" \
      --cpus "${ONKO_RUN_CPUS:-8}" \
      --memory "${ONKO_RUN_MEMORY:-64G}" \
      --walltime "${ONKO_RUN_WALLTIME:-08:00:00}" \
      "${GPU_PARTITION_ARGS[@]}"
  )"
  ONKO_SLURM_GPU_REQUEST="gpu:$ONKO_NGPUS"
  export ONKO_SLURM_PARTITION ONKO_SLURM_GPU_REQUEST
  echo "Using automatically selected Randi GPU partition: $ONKO_SLURM_PARTITION"
fi
bash "$SCRIPT_DIR/check.sh"
mkdir -p "$ONKO_HPC_ROOT/logs"

if [[ "$ONKO_HPC_SITE" == polaris ]]; then
  : "${ONKO_PBS_ACCOUNT:?Set ONKO_PBS_ACCOUNT to your ALCF project allocation}"
  qsub -A "$ONKO_PBS_ACCOUNT" -q "${ONKO_PBS_QUEUE:-debug}" \
    -l "select=1:system=polaris:ngpus=${ONKO_PBS_NGPUS:-$ONKO_NGPUS}" \
    -l walltime="${ONKO_RUN_WALLTIME:-08:00:00}" \
    -l filesystems="${ONKO_PBS_FILESYSTEMS:-home:grand}" \
    -v "ONKOLOOP=$ONKOLOOP,ONKO_HPC_SITE=$ONKO_HPC_SITE,ONKO_HPC_ROOT=$ONKO_HPC_ROOT,ONKOLOOP_ENV_PREFIX=$ONKOLOOP_ENV_PREFIX,ONKO_DATA_ROOT=$ONKO_DATA_ROOT,ONKO_OLLAMA_ROOT=$ONKO_OLLAMA_ROOT,OLLAMA_MODELS=$OLLAMA_MODELS,BIOEXEC_KG=$BIOEXEC_KG,BIOEXEC_KG_EXEC=$BIOEXEC_KG_EXEC,BIOEXEC_HARMONIZOME=$BIOEXEC_HARMONIZOME,PAPER=$PAPER,SUPP=${SUPP:-},MODEL_KEY=$MODEL_KEY,OLLAMA_MODEL_TAG=$OLLAMA_MODEL_TAG,OUT_DIR=${OUT_DIR:-$ONKO_HPC_ROOT/outputs},TOP_K=${TOP_K:-2}" \
    "$SCRIPT_DIR/run_paper_job.sh"
else
  : "${ONKO_SLURM_PARTITION:?Set ONKO_SLURM_PARTITION to a GPU partition available on Randi}"
  sbatch --parsable --partition="$ONKO_SLURM_PARTITION" --gres="${ONKO_SLURM_GPU_REQUEST:-gpu:$ONKO_NGPUS}" \
    --cpus-per-task="${ONKO_RUN_CPUS:-8}" --mem="${ONKO_RUN_MEMORY:-64G}" \
    --time="${ONKO_RUN_WALLTIME:-08:00:00}" --no-requeue \
    --output="$ONKO_HPC_ROOT/logs/onkoloop_run_%j.out" \
    --export=ALL,PAPER="$PAPER",SUPP="${SUPP:-}",MODEL_KEY="$MODEL_KEY",OLLAMA_MODEL_TAG="$OLLAMA_MODEL_TAG",ONKO_HPC_SITE="$ONKO_HPC_SITE",ONKO_HPC_ROOT="$ONKO_HPC_ROOT",ONKOLOOP_ENV_PREFIX="$ONKOLOOP_ENV_PREFIX",ONKO_DATA_ROOT="$ONKO_DATA_ROOT",ONKO_OLLAMA_ROOT="$ONKO_OLLAMA_ROOT",OLLAMA_MODELS="$OLLAMA_MODELS",BIOEXEC_KG="$BIOEXEC_KG",BIOEXEC_KG_EXEC="$BIOEXEC_KG_EXEC",BIOEXEC_HARMONIZOME="$BIOEXEC_HARMONIZOME",OUT_DIR="${OUT_DIR:-$ONKO_HPC_ROOT/outputs}",TOP_K="${TOP_K:-2}" \
    "$SCRIPT_DIR/run_paper_job.sh"
fi
