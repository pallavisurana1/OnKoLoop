#!/usr/bin/env bash
#SBATCH --job-name=onko_step6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onko_step6_%j.out
#SBATCH --error=/scratch/suranap/logs/onko_step6_%j.err
# STEP 6 — turn every earlier step's output into comparison tables and the manuscript figures.
# Safe to re-run any time (e.g. after the Argo arm or the human ratings arrive).
set -euo pipefail
source "${ONKOLOOP:-${SLURM_SUBMIT_DIR:-$PWD}}/steps/common.sh"
: "${BENCHMARK_ID:?BENCHMARK_ID is required}"
export MPLCONFIGDIR="/tmp/onko_step6_${SLURM_JOB_ID:-manual}"; mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR"
activate_env
ROOT="$OUT_BASE/$BENCHMARK_ID"
python "$STEPS/step3_gwasmeta/compare.py" --root "$ROOT" --out-dir "$ROOT/comparison" \
  --repeats "$REPEATS_GWAS" || echo "step3 comparison incomplete (see summary)"
python "$STEPS/step2_retracted_pairs/compare.py" --root "$ROOT" --out-dir "$ROOT/comparison" \
  --repeats "$REPEATS_PAIRS" --pairs-dir "$PAIRS_STAGE" || echo "step2 comparison incomplete"
python "$STEPS/step4_plain_llm_baseline/compare.py" --root "$ROOT" --out-dir "$ROOT/comparison" \
  || echo "step4 comparison incomplete"
python "$STEPS/step6_figures/make_manuscript_figures.py" --root "$ROOT" --out-dir "$ROOT/manuscript_figures" \
  --pairs-dir "$PAIRS_STAGE"
echo "STEP6 DONE: tables in $ROOT/comparison ; figures in $ROOT/manuscript_figures"
