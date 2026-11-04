#!/usr/bin/env bash
#SBATCH --job-name=onko_step5_scifact
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onko_step5_%A_%a.out
#SBATCH --error=/scratch/suranap/logs/onko_step5_%A_%a.err
# STEP 5a — one task per model: score OnKoLoop's evidence-labelling component on SciFact (public ground truth).
# Needs SciFact on disk first: bash steps/step5_public_benchmarks/fetch_scifact.sh   (submit_all.sh does this on the login node)
set -euo pipefail
source "${ONKOLOOP:-${SLURM_SUBMIT_DIR:-$PWD}}/steps/common.sh"
: "${BENCHMARK_ID:?submit with steps/submit_all.sh}"
OUT="$OUT_BASE/$BENCHMARK_ID/step5_public_benchmarks/scifact"; DATA="$OUT_BASE/datasets/scifact"
test -s "$DATA/claims_dev.jsonl" || { echo "SciFact missing: run fetch_scifact.sh" >&2; exit 1; }
IFS=$'\t' read -r MODEL_KEY MODEL_TAG MODEL_LABEL MODEL_AXIS < <(grep -v '^#' "$MODEL_TABLE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
SLUG="$(tr ':/. ' '____' <<<"$MODEL_TAG" | tr -cd '[:alnum:]_-')"
activate_env; export EXECUTOR_LLM_BACKEND=ollama
model_config "$GEN_CONFIG_SRC" "$OUT/$SLUG/config.json" "$MODEL_TAG"
ollama_up
ollama list | awk 'NR>1 {print $1}' | grep -Fx "$MODEL_TAG" >/dev/null
python "$STEPS/step5_public_benchmarks/scifact_eval.py" --data-dir "$DATA" --config "$OUT/$SLUG/config.json" \
  --out-dir "$OUT/$SLUG" --max-pairs "${SCIFACT_PAIRS:-300}"
echo "$MODEL_LABEL" > "$OUT/$SLUG/model_label.txt"
echo "STEP5 DONE: $MODEL_TAG"
