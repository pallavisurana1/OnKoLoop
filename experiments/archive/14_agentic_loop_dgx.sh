#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_agentic_loop
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_agentic_loop_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_agentic_loop_%j.err
# Live small-model exercise of the agentic loop with PER-ROLE models (activated 2026-08-20).
#
# Each agent now resolves its own model: BIOEXEC_<ROLE>_MODEL env > models.yaml roles: >
# $EXECUTOR_LLM. This script runs a cheap-planner / stronger-coder mix and proves, in order:
#   1. preflight — every role's model resolves and answers (printed per role)
#   2. the raw Planner→Coder→Executor→Synthesizer loop completes a toy task
#   3. one hypothesis runs through the full spine with --execute and NO --model,
#      so the per-role mix (not a single override) drives the executor
#
#   sbatch --export=ALL,PAPER=/path/paper.pdf experiments/14_agentic_loop_dgx.sh
#
# Optional:
#   BIOEXEC_PLANNER_MODEL=nemotron-nano-4b-dgx      planning is cheap — smallest model
#   BIOEXEC_CODER_MODEL=qwen3-14b-dgx               codegen needs the stronger one
#   BIOEXEC_SYNTHESIZER_MODEL=nemotron-nano-4b-dgx  narrative only — smallest model
#   EXECUTOR_LLM=qwen3:14b                          fallback for unset roles (executor, retriever)
#
# Run experiments/13_run_all_tests.sh first (free, no GPU) — it proves the wiring so this
# job spends GPU time only on model behaviour.
set -euo pipefail

: "${PAPER:?Pass PAPER=/absolute/path/to/paper.pdf to sbatch}"
export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"
export PATH=/scratch/suranap/ollama_bin/bin:$PATH
export OLLAMA_MODELS=/scratch/suranap/ollama/models
OLLAMA_PORT_SEED="${SLURM_JOB_ID:-$$}"
export OLLAMA_PORT="${OLLAMA_PORT:-$((21000 + OLLAMA_PORT_SEED % 20000))}"
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export EXECUTOR_LLM_BACKEND=ollama
# The per-role mix under test: cheap planner/synthesizer, stronger coder.
export BIOEXEC_PLANNER_MODEL="${BIOEXEC_PLANNER_MODEL:-nemotron-nano-4b-dgx}"
export BIOEXEC_CODER_MODEL="${BIOEXEC_CODER_MODEL:-qwen3-14b-dgx}"
export BIOEXEC_SYNTHESIZER_MODEL="${BIOEXEC_SYNTHESIZER_MODEL:-nemotron-nano-4b-dgx}"
export EXECUTOR_LLM="${EXECUTOR_LLM:-qwen3:14b}"
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_matplotlib_${SLURM_JOB_ID:-manual}}"
mkdir -p "$MPLCONFIGDIR" /scratch/suranap/logs
echo "SLURM isolation: job=${SLURM_JOB_ID:-manual} ollama=$OLLAMA_HOST"
echo "role mix: planner=$BIOEXEC_PLANNER_MODEL coder=$BIOEXEC_CODER_MODEL synthesizer=$BIOEXEC_SYNTHESIZER_MODEL fallback=$EXECUTOR_LLM"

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

cd "$ONKOLOOP/pipeline"

echo
echo "-- 1/3 per-role preflight: every role must resolve AND answer --"
python - <<'EOF'
from biomedical_executor.loop import llm
for role in ("planner", "coder", "synthesizer", "executor", "retriever"):
    spec = llm.check_reachable(role=role)   # raises loudly if unreachable
    print(f"  {role:<12} -> {spec.tag()}")
EOF

echo
echo "-- 2/3 raw agentic loop on a toy task (roles drive; no --model) --"
python -m biomedical_executor.loop.runner --task stats --local --retries 3

echo
echo "-- 3/3 one hypothesis through the full spine (per-role executor) --"
[ -f "$PAPER" ] || { echo "paper not found: $PAPER"; exit 1; }
OUT_DIR="${OUT_DIR:-$ONKOLOOP/outputs/runs}"
python -m biomedical_executor.coscientist.cli --backend ollama \
  --generator-config "$ONKOLOOP/generator/configs/dgx_spark_fast_4b.json" \
  --model-profile local_nvidia_nemotron --top-k 1 --out-dir "$OUT_DIR" \
  --mode paper --paper "$PAPER" --execute

RUN_ROOT="$(find "$OUT_DIR/paper" -maxdepth 1 -type d -name 'run_*' -print | sort | tail -n 1)"
[ -n "$RUN_ROOT" ] || { echo "no run folder produced" >&2; exit 1; }
echo "run root: $RUN_ROOT"
# The evidence contract must be observable: a Ralph journal beside each executor log.
JOURNALS="$(find "$RUN_ROOT" -name '*.ralph.json' | wc -l | tr -d ' ')"
echo "ralph journals written: $JOURNALS"
[ "$JOURNALS" -gt 0 ] || { echo "FAIL: no Ralph journal — executor stage never ran" >&2; exit 1; }
grep -l '"complete": true' $(find "$RUN_ROOT" -name '*.ralph.json') >/dev/null \
  && echo "PASS: at least one hypothesis satisfied the evidence contract" \
  || echo "WARN: no journal reached complete=true — read the exec logs in $RUN_ROOT"
echo "ONKOLOOP_AGENTIC_LOOP_DGX: done"
