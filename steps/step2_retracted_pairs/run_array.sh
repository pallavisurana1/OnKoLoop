#!/usr/bin/env bash
#SBATCH --job-name=onko_exp1_pairs
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onko_exp1_%A_%a.out
#SBATCH --error=/scratch/suranap/logs/onko_exp1_%A_%a.err
# EXPERIMENT 1 — confidence check. 5 flawed + 5 matched comparator papers (10 PDFs)
# x 5 models x REPEATS_PAIRS, paper mode, hybrid policy. Array size is set by submit_all.sh:
#   N_TASKS = n_papers * n_models * REPEATS_PAIRS. The flawed/comparator label is never given to OnKoLoop; the test is whether it scores/flags the retracted paper lower.
set -euo pipefail
source "${ONKOLOOP:-${SLURM_SUBMIT_DIR:-$PWD}}/steps/common.sh"
: "${BENCHMARK_ID:?submit with submit_all.sh}"
export BENCH_ROOT="$OUT_BASE/$BENCHMARK_ID"
PAIRS_TSV="$PAIRS_STAGE/pairs.tsv"; test -s "$PAIRS_TSV"
R="$REPEATS_PAIRS"; M="$(count_rows "$MODEL_TABLE")"
T=${SLURM_ARRAY_TASK_ID:?submit as a Slurm array}
PAPER_IDX=$((T / (M * R))); MODEL_IDX=$(((T / R) % M)); REPEAT=$((T % R + 1))
IFS=$'\t' read -r CODE PAIR_ID PAPER < <(sed -n "$((PAPER_IDX + 2))p" "$PAIRS_TSV")
test -n "${CODE:-}" || { echo "no paper for task $T" >&2; exit 2; }
IFS=$'\t' read -r MODEL_KEY MODEL_TAG MODEL_LABEL MODEL_AXIS < <(grep -v '^#' "$MODEL_TABLE" | sed -n "$((MODEL_IDX + 1))p")
METHOD_KEY=hybrid
SLUG="$(tr ':/. ' '____' <<<"$MODEL_TAG" | tr -cd '[:alnum:]_-')"
CELL="${CODE}_${SLUG}_r${REPEAT}"
export BENCH_MODE=paper EXPERIMENT=pairs PAPER MODEL_KEY MODEL_TAG MODEL_LABEL METHOD_KEY REPEAT
export PAIR_CODE="$CODE" PAIR_ID
export RUN_STAMP="${BENCHMARK_ID}_pairs_${CELL}"
export TASK_OUT_ROOT="$BENCH_ROOT/step2_retracted_pairs/cells/$CELL"
export RUN_DIR="$TASK_OUT_ROOT/paper/run_$RUN_STAMP"
export CONFIG_PATH="$BENCH_ROOT/step2_retracted_pairs/configs/${CELL}.json"
export STATUS_FILE="$BENCH_ROOT/step2_retracted_pairs/status/${CELL}.json"
export STATUS_FIELDS="EXPERIMENT BENCHMARK_ID BENCH_MODE PAIR_CODE PAIR_ID MODEL_KEY MODEL_TAG MODEL_LABEL METHOD_KEY repeat RUN_STAMP RUN_DIR"
export repeat="$REPEAT" TOP_K="${TOP_K:-2}"
# Same neutral prompt for every paper: the label is never given to the models.
export PROMPT="Controlled validation. Generate paper-grounded, computationally testable hypotheses from the attached paper. Separate source claims, alternative mechanisms, confounders, decisive tests, known evidence, and speculation. Do not infer biological truth from model scores."
activate_env
run_cell
