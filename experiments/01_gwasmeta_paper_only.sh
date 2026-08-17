#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_gwasmeta_paper
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_gwasmeta_paper_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_gwasmeta_paper_%j.err

# Generate paper-grounded hypotheses, the paper report, and Figure 1 for GWASMeta.pdf.
set -euo pipefail

export ONKOLOOP=/scratch/suranap/git_dir/OnKoLoop
export PAPER="$ONKOLOOP/inputs/papers/GWASMeta.pdf"
export OUTPUT_ROOT="$ONKOLOOP/outputs/runs"
export FIGURE_ROOT="$OUTPUT_ROOT/figures/gwasmeta_paper_only"

export MAMBA_ROOT_PREFIX=/scratch/suranap/micromamba
export PATH="/scratch/suranap/ollama_bin/bin:$PATH"
export OLLAMA_MODELS=/scratch/suranap/ollama/models
OLLAMA_PORT_SEED="${SLURM_JOB_ID:-$$}"
export OLLAMA_PORT="${OLLAMA_PORT:-$((20000 + OLLAMA_PORT_SEED % 20000))}"
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export EXECUTOR_LLM_BACKEND=ollama
export EXECUTOR_LLM=nemotron-nano-30b-dgx
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_KG_EXEC=/scratch/suranap/hypoloop_data/kg_subsets/executor
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
export BIOEXEC_ANALYSIS_BACKEND=generic
export BIOEXEC_RALPH_ROUNDS=2
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/onkoloop_gwasmeta_paper_${SLURM_JOB_ID:-manual}"

RUN_STAMP="$(date +%y%m%d_%H%M%S)_${SLURM_JOB_ID:-manual}"
RUN_DIR="$OUTPUT_ROOT/paper/run_$RUN_STAMP"
FIGURE_DIR="$FIGURE_ROOT/run_$RUN_STAMP"

mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR" "$OUTPUT_ROOT" "$FIGURE_DIR"
echo "SLURM isolation: job=${SLURM_JOB_ID:-manual} restart=${SLURM_RESTART_COUNT:-0} ollama=$OLLAMA_HOST"

eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"

test -s "$PAPER" || {
  echo "Paper missing or empty: $PAPER" >&2
  exit 1
}

OLLAMA_PID=""
cleanup_ollama() {
  if test -n "$OLLAMA_PID" && kill -0 "$OLLAMA_PID" 2>/dev/null; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup_ollama EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

probe_ollama='import os, sys, urllib.request
try:
    response = urllib.request.urlopen("http://" + os.environ["OLLAMA_HOST"] + "/api/tags", timeout=3)
    sys.exit(0 if response.status == 200 else 1)
except Exception:
    sys.exit(1)'

if ! python -c "$probe_ollama"; then
  ollama serve >"/tmp/ollama_gwasmeta_paper_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 30); do
    sleep 1
    python -c "$probe_ollama" && break
  done
fi

python -c "$probe_ollama" || {
  echo "Ollama did not start at $OLLAMA_HOST" >&2
  exit 1
}

ollama list | grep -F "nemotron-3-nano:30b" >/dev/null || {
  echo "Required Ollama model is missing: nemotron-3-nano:30b" >&2
  exit 1
}

cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode paper

python -m biomedical_executor.coscientist.cli \
  --mode paper \
  --paper "$PAPER" \
  --prompt "Generate alternative, computationally testable cancer hypotheses from GWASMeta.pdf. Distinguish claims stated by the paper from OnKoLoop hypotheses, assess confounders and limitations, corroborate claims with recorded literature evidence, and propose decisive follow-up analyses without overstating evidence." \
  --backend ollama \
  --model nemotron-nano-30b-dgx \
  --generator-config "$ONKOLOOP/generator/configs/gwasmeta_single_model.json" \
  --model-profile local_open_weight \
  --top-k "${TOP_K:-2}" \
  --stamp "$RUN_STAMP" \
  --out-dir "$OUTPUT_ROOT"

HYPOTHESES_JSON="$RUN_DIR/generator/hypotheses.json"
test -s "$HYPOTHESES_JSON" || {
  echo "Expected hypotheses artifact was not produced: $HYPOTHESES_JSON" >&2
  exit 1
}

python "$ONKOLOOP/generator/scripts/make_paper_figures.py" hypotheses \
  --input "$HYPOTHESES_JSON" \
  --out-dir "$FIGURE_DIR"

test -s "$FIGURE_DIR/figure1_hypothesis_generation.png"
test -s "$FIGURE_DIR/figure1_hypothesis_generation.pdf"

echo "GWASMETA_PAPER_ONLY: SUCCESS"
echo "Run directory: $RUN_DIR"
echo "Generator report: $RUN_DIR/generator/hypotheses_report.pdf"
echo "Analysis-loop report: $RUN_DIR/report.pdf"
echo "Figure 1: $FIGURE_DIR/figure1_hypothesis_generation.png"
