#!/usr/bin/env bash
#SBATCH --job-name=onko_step4_base
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onko_step4_%A_%a.out
#SBATCH --error=/scratch/suranap/logs/onko_step4_%A_%a.err
# STEP 4 — baseline: the same 5 models asked directly ("here is a paper, propose hypotheses"), then scored
# by the same evidence + critic as OnKoLoop. Answers: does OnKoLoop's scaffolding add anything?
# Array layout (size set by submit_all.sh):  [GWASMeta x models x REPEATS_GWAS] then [10 pair papers x models x REPEATS_PAIRS]
set -euo pipefail
source "${ONKOLOOP:-${SLURM_SUBMIT_DIR:-$PWD}}/steps/common.sh"
: "${BENCHMARK_ID:?submit with steps/submit_all.sh}"
BENCH_ROOT="$OUT_BASE/$BENCHMARK_ID"; OUT="$BENCH_ROOT/step4_plain_llm_baseline"
M="$(count_rows "$MODEL_TABLE")"; RG="$REPEATS_GWAS"; RP="$REPEATS_PAIRS"
T=${SLURM_ARRAY_TASK_ID:?submit as a Slurm array}; NG=$((M * RG))
if [ "$T" -lt "$NG" ]; then
  KIND=gwasmeta; MODEL_IDX=$((T / RG)); REPEAT=$((T % RG + 1)); PAPER="$GWAS_PAPER"; PAIR_CODE=""; PAIR_ID=""; CODE=GWASMeta
else
  KIND=pair; U=$((T - NG)); P=$((U / (M * RP))); MODEL_IDX=$(((U / RP) % M)); REPEAT=$((U % RP + 1))
  IFS=$'\t' read -r PAIR_CODE PAIR_ID PAPER < <(sed -n "$((P + 2))p" "$PAIRS_STAGE/pairs.tsv"); CODE="$PAIR_CODE"
fi
IFS=$'\t' read -r MODEL_KEY MODEL_TAG MODEL_LABEL MODEL_AXIS < <(grep -v '^#' "$MODEL_TABLE" | sed -n "$((MODEL_IDX + 1))p")
SLUG="$(tr ':/. ' '____' <<<"$MODEL_TAG" | tr -cd '[:alnum:]_-')"; CELL="${CODE}_${SLUG}_r${REPEAT}"
export EXPERIMENT=baseline BENCH_MODE=paper METHOD_KEY=plain_llm KIND PAIR_CODE PAIR_ID MODEL_KEY MODEL_TAG MODEL_LABEL repeat="$REPEAT"
export RUN_STAMP="${BENCHMARK_ID}_baseline_${CELL}" RUN_DIR="$OUT/cells/$CELL"
export STATUS_FILE="$OUT/status/${CELL}.json"
export STATUS_FIELDS="EXPERIMENT BENCHMARK_ID BENCH_MODE KIND PAIR_CODE PAIR_ID MODEL_KEY MODEL_TAG MODEL_LABEL METHOD_KEY repeat RUN_STAMP RUN_DIR"
mkdir -p "$OUT/status" "$RUN_DIR"
activate_env; export EXECUTOR_LLM_BACKEND=ollama
model_config "$GEN_CONFIG_SRC" "$OUT/configs/${SLUG}.json" "$MODEL_TAG"
OK=0; trap 'rc=$?; [ "$OK" = 1 ] || write_status failed "$rc"; [ -n "${OLLAMA_PID:-}" ] && kill "$OLLAMA_PID" 2>/dev/null; exit $rc' EXIT
write_status running 0
ollama_up
ollama list | awk 'NR>1 {print $1}' | grep -Fx "$MODEL_TAG" >/dev/null
python "$STEPS/step4_plain_llm_baseline/plain_llm_baseline.py" --paper "$PAPER" \
  --config "$OUT/configs/${SLUG}.json" --out-dir "$RUN_DIR" --n "${BASELINE_N:-5}"
test -s "$RUN_DIR/generator/hypotheses.json"
OK=1; write_status complete 0
echo "STEP4 DONE: $KIND $CODE $MODEL_TAG r$REPEAT"
