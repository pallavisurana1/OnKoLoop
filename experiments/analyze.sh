#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_analyze
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_analyze_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_analyze_%j.err
# POINT IT AT A DIRECTORY — the agent screens the files and decides what to use.
#
# You provide: DATA_DIR (the directory) and ASSAY (rna | atac | free text).
# The pipeline's own sniffers + agent pick the count matrix / metadata / whatever from the
# inventory, RNA-seq differential expression runs through the validated NEXTFLOW pipeline
# (BIOEXEC_ANALYSIS_BACKEND=nextflow, using this job's CPUs), and anything Nextflow has no
# contract for (ATAC peaks, etc.) falls to the sandboxed agentic executor instead —
# it is never silently forced through the wrong pipeline.
#
#   sbatch --export=ALL,DATA_DIR=/scratch/suranap/my_data,ASSAY=rna experiments/analyze.sh
#
# Knobs: PROMPT (extra instructions), MODEL (registry key, default nemotron-nano-30b-dgx),
#        TOP_K (default 3), CPUS (Nextflow threads, default = SLURM allocation).
set -euo pipefail

: "${DATA_DIR:?Pass DATA_DIR=/absolute/path/to/your/data/directory}"
export ASSAY="${ASSAY:-rna}"
export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# ── environment (same stack as run.sh) ────────────────────────────────────────────────
java -version 2>&1 | grep -qE 'version "(1[7-9]|[2-9][0-9])' \
  || module load "${JAVA_MODULE:-openjdk}" 2>/dev/null || true
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"
export PATH="/scratch/suranap/ollama_bin/bin:$PATH"
export OLLAMA_MODELS=/scratch/suranap/ollama/models
export OLLAMA_PORT="${OLLAMA_PORT:-$((22000 + ${SLURM_JOB_ID:-$$} % 20000))}"
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export EXECUTOR_LLM_BACKEND=ollama
export MODEL="${MODEL:-nemotron-nano-30b-dgx}"
export EXECUTOR_LLM="$MODEL"
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_KG_EXEC=/scratch/suranap/hypoloop_data/kg_subsets/executor
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
# THE POINT OF THIS SCRIPT: validated analysis goes through Nextflow, on this job's CPUs.
export BIOEXEC_ANALYSIS_BACKEND=nextflow
export ONKOLOOP_NEXTFLOW="${ONKOLOOP_NEXTFLOW:-$ONKOLOOP/tools/nextflow}"
export NXF_OPTS="-Dnxf.pool.maxThreads=${CPUS:-${SLURM_CPUS_PER_TASK:-8}}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/onkoloop_analyze_${SLURM_JOB_ID:-manual}"
RUN_STAMP="$(date +%y%m%d_%H%M%S)_${SLURM_JOB_ID:-manual}"
OUTPUT_ROOT="$ONKOLOOP/outputs/runs"
mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR"
[ -x "$ONKOLOOP_NEXTFLOW" ] || echo "note: tools/nextflow missing (run experiments/setup.sh) — DE will fall back to the local validated adapter"

# ── inventory the directory: every plausible data file goes to the agent to screen ───
[ -d "$DATA_DIR" ] || { echo "DATA_DIR not found: $DATA_DIR" >&2; exit 1; }
DATA_ARGS=(); n=0
while IFS= read -r f; do
  DATA_ARGS+=(--data "$f"); n=$((n+1))
done < <(find "$DATA_DIR" -maxdepth 2 -type f \
           \( -iname '*.tsv' -o -iname '*.csv' -o -iname '*.txt' -o -iname '*.gz' \
              -o -iname '*.h5' -o -iname '*.h5ad' -o -iname '*.bed' -o -iname '*.narrowPeak' \
              -o -iname '*.mtx' -o -iname '*.parquet' \) | sort | head -40)
[ "$n" -gt 0 ] || { echo "no data files found under $DATA_DIR" >&2; exit 1; }
echo "screening $n file(s) from $DATA_DIR as assay=$ASSAY"

# ── ollama up ─────────────────────────────────────────────────────────────────────────
OLLAMA_PID=""
cleanup() { [ -n "$OLLAMA_PID" ] && kill "$OLLAMA_PID" 2>/dev/null && wait "$OLLAMA_PID" 2>/dev/null || true; }
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
probe='import os,sys,urllib.request
try: sys.exit(0 if urllib.request.urlopen("http://"+os.environ["OLLAMA_HOST"]+"/api/tags",timeout=3).status==200 else 1)
except Exception: sys.exit(1)'
if ! python -c "$probe"; then
  ollama serve >"/tmp/ollama_analyze_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 45); do sleep 1; python -c "$probe" && break; done
fi
python -c "$probe" || { echo "Ollama did not start at $OLLAMA_HOST" >&2; exit 1; }

# ── the run: data+prompt mode — the agent screens, chooses, analyzes ──────────────────
cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode data+prompt
python -m biomedical_executor.coscientist.cli \
  --mode data+prompt "${DATA_ARGS[@]}" \
  --prompt "This directory contains ${ASSAY} data. Screen the supplied files yourself: identify which are the measurement matrix, sample metadata, annotations, or irrelevant, and state what you chose and why. Then generate computationally testable hypotheses appropriate for ${ASSAY} data and test them against the chosen files with named features and expected directions. Use the validated pipeline for any standard analysis it supports; do not force an incompatible assay through it. ${PROMPT:-}" \
  --backend ollama --model "$MODEL" \
  --generator-config "$ONKOLOOP/generator/configs/luad_single_model.json" \
  --model-profile local_open_weight --top-k "${TOP_K:-3}" \
  --stamp "$RUN_STAMP" --out-dir "$OUTPUT_ROOT"

RUN_DIR="$OUTPUT_ROOT/data+prompt/run_$RUN_STAMP"
test -s "$RUN_DIR/report.md" || { echo "no report produced — see log above" >&2; exit 1; }
echo "ONKOLOOP_ANALYZE: SUCCESS"
echo "Run    : $RUN_DIR"
echo "Report : $RUN_DIR/report.pdf"
