#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_paper
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_paper_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_paper_%j.err
# srun --partition=gpuq \
#      --gres=gpu:1 \
#      --cpus-per-task=8 \
#      --mem=64G \
#      --time=08:00:00 \
#      --job-name=onkoloop_paper \
#      --export=ALL \
#      --pty bash
# Full paper experiment: local generation -> Europe PMC corroboration -> OptimusKG
# requirements -> Biomni-lake provisioning when a requested resource is available ->
# local sandboxed analysis -> report.
#
# Submit a paper-only evidence run:
#   sbatch --export=ALL,PAPER=/scratch/suranap/papers/my_cancer_paper.pdf 01_paper_hypotheses.sh
#
# To test paper-derived hypotheses against a supplied dataset as well, add PAPER_DATA:
#   sbatch --export=ALL,PAPER=/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop/inputs/papers/GWASMeta.pdf,PAPER_DATA=/scratch/.../matrix.tsv 01_paper_hypotheses.sh
#
# The lake is available to the Provider, but is used only when a hypothesis genuinely
# requests a resource it can resolve. This script never claims that arbitrary lake files
# validate a hypothesis.
set -euo pipefail

: "${PAPER:?Pass PAPER=/absolute/path/to/paper.pdf to sbatch}"
export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"
export PATH=/scratch/suranap/ollama_bin/bin:$PATH
export OLLAMA_MODELS=/scratch/suranap/ollama/models
# models.yaml constructs http://${OLLAMA_HOST}/v1, so this must be host:port only.
OLLAMA_PORT_SEED="${SLURM_JOB_ID:-$$}"
export OLLAMA_PORT="${OLLAMA_PORT:-$((20000 + OLLAMA_PORT_SEED % 20000))}"
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export EXECUTOR_LLM_BACKEND=ollama
# MODEL overrides the registry key for EVERY agent role (cli --model is the sovereign
# default). Sweeps pass MODEL via sbatch --export; default preserves historic behaviour.
export MODEL="${MODEL:-nemotron-nano-30b-dgx}"
export EXECUTOR_LLM="$MODEL"
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_KG_EXEC=/scratch/suranap/hypoloop_data/kg_subsets/executor
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
export PYTHONPATH="$ONKOLOOP/pipeline:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
# generic|local|clawbio|nextflow — nextflow routes DE through nextflow/main.nf via
# nextflow_de.py; the launcher is resolved from $ONKOLOOP_NEXTFLOW (set below).
export BIOEXEC_ANALYSIS_BACKEND="${BIOEXEC_ANALYSIS_BACKEND:-generic}"
export ONKOLOOP_NEXTFLOW="${ONKOLOOP_NEXTFLOW:-/scratch/suranap/hypoloop_data/nextflow}"
export BIOEXEC_RALPH_ROUNDS=2
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_matplotlib_${SLURM_JOB_ID:-manual}}"
mkdir -p "$MPLCONFIGDIR" /scratch/suranap/logs
echo "SLURM isolation: job=${SLURM_JOB_ID:-manual} restart=${SLURM_RESTART_COUNT:-0} ollama=$OLLAMA_HOST"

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

probe='import os,urllib.request,sys
try:
    sys.exit(0 if urllib.request.urlopen("http://" + os.environ["OLLAMA_HOST"] + "/api/tags", timeout=3).status == 200 else 1)
except Exception: sys.exit(1)'
if ! python -c "$probe"; then
  ollama serve > "/tmp/ollama_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 30); do sleep 1; python -c "$probe" && break; done
fi
python -c "$probe" || { echo "Ollama did not start at $OLLAMA_HOST"; exit 1; }

[ -f "$PAPER" ] || { echo "paper not found: $PAPER"; exit 1; }
cd "$ONKOLOOP/pipeline"
if [ -n "${PAPER_DATA:-}" ]; then
  RUN_MODE=paper+data
else
  RUN_MODE=paper
fi
python -m biomedical_executor.coscientist.preflight --mode "$RUN_MODE" || exit 1

# Shared root with data-analysis jobs; the CLI creates paper/run_* or paper+data/run_* below it.
OUTPUT_ROOT="${OUTPUT_ROOT:-$ONKOLOOP/outputs/runs}"
OUT_DIR="${OUT_DIR:-$OUTPUT_ROOT}"
FIGURE_OUT_DIR="${FIGURE_OUT_DIR:-$OUTPUT_ROOT/figures/paper_evidence}"
CMD=(python -m biomedical_executor.coscientist.cli --backend ollama --model "$MODEL"
     --generator-config "$ONKOLOOP/generator/configs/luad_single_model.json"
     --model-profile local_open_weight --top-k "${TOP_K:-2}" --out-dir "$OUT_DIR" --paper "$PAPER")
# Optional companion supplementary PDF: --paper is action="append" in cli.py, so a second
# flag folds its text into the same hybrid retrieval index (same behaviour as 02_*.sh).
if [ -n "${SUPP:-}" ]; then
  [ -f "$SUPP" ] || { echo "SUPP not found: $SUPP"; exit 1; }
  CMD+=(--paper "$SUPP")
fi
if [ -n "${PAPER_DATA:-}" ]; then
  [ -f "$PAPER_DATA" ] || { echo "PAPER_DATA not found: $PAPER_DATA"; exit 1; }
  CMD+=(--mode paper+data --data "$PAPER_DATA" --prompt "${PAPER_PROMPT:-Generate alternative, computationally testable cancer hypotheses from the paper; corroborate them with recorded public literature evidence and test feasible hypotheses against the supplied data.}")
else
  CMD+=(--mode paper --prompt "${PAPER_PROMPT:-Generate alternative, computationally testable cancer hypotheses from this paper. Corroborate them using recorded public literature evidence and stage only relevant available resources.}")
fi
printf 'Running:'; printf ' %q' "${CMD[@]}"; echo
"${CMD[@]}"

# Figure 1 is generated deterministically from the saved generator artifact: it visualises
# retrieval, agent perspectives, rank scores, audit dimensions, time, and reported tokens.
HYPOTHESES_JSON="$(find "$OUT_DIR/$RUN_MODE" -type f -path '*/generator/hypotheses.json' -print | sort | tail -n 1)"
[ -n "$HYPOTHESES_JSON" ] || { echo "Generator hypotheses.json was not produced" >&2; exit 1; }
RUN_LABEL="$(basename "$(dirname "$(dirname "$HYPOTHESES_JSON")")")"
python "$ONKOLOOP/generator/scripts/make_paper_figures.py" hypotheses \
  --input "$HYPOTHESES_JSON" --out-dir "$FIGURE_OUT_DIR/$RUN_LABEL"
echo "Paper hypotheses: $HYPOTHESES_JSON"
echo "Figure 1: $FIGURE_OUT_DIR/$RUN_LABEL/figure1_hypothesis_generation.png"
