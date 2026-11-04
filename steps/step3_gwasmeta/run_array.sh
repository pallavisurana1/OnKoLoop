#!/usr/bin/env bash
#SBATCH --job-name=onko_exp2_gwas
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onko_exp2_%A_%a.out
#SBATCH --error=/scratch/suranap/logs/onko_exp2_%A_%a.err
# EXPERIMENT 2 — GWASMeta.pdf, one BENCH_MODE (paper | paper+data) per submission,
# models x methods x REPEATS_GWAS. Array size is set by submit_all.sh.
set -euo pipefail
source "${ONKOLOOP:-${SLURM_SUBMIT_DIR:-$PWD}}/steps/common.sh"
: "${BENCHMARK_ID:?submit with submit_all.sh}"; : "${BENCH_MODE:?paper or paper+data}"
case "$BENCH_MODE" in paper|paper+data) ;; *) echo "bad BENCH_MODE" >&2; exit 2;; esac
export BENCH_ROOT="$OUT_BASE/$BENCHMARK_ID"
export PUBLIC_DATA="$BENCH_ROOT/step0_setup/public_data/paper_public_data.tsv"
R="$REPEATS_GWAS"; M="$(count_rows "$MODEL_TABLE")"; K="$(count_rows "$METHOD_TABLE")"
T=${SLURM_ARRAY_TASK_ID:?submit as a Slurm array}
MODEL_IDX=$((T / (K * R))); METHOD_IDX=$(((T / R) % K)); REPEAT=$((T % R + 1))
IFS=$'\t' read -r MODEL_KEY MODEL_TAG MODEL_LABEL MODEL_AXIS < <(grep -v '^#' "$MODEL_TABLE" | sed -n "$((MODEL_IDX + 1))p")
IFS=$'\t' read -r METHOD_KEY METHOD_LABEL METHOD_DESCRIPTION < <(grep -v '^#' "$METHOD_TABLE" | sed -n "$((METHOD_IDX + 1))p")
SLUG="$(tr ':/. ' '____' <<<"$MODEL_TAG" | tr -cd '[:alnum:]_-')"; MODETAG="${BENCH_MODE//+/_}"
CELL="${METHOD_KEY}_${SLUG}_r${REPEAT}"
export EXPERIMENT=gwasmeta PAPER="$GWAS_PAPER" MODEL_KEY MODEL_TAG MODEL_LABEL MODEL_AXIS METHOD_KEY METHOD_LABEL REPEAT
export RUN_STAMP="${BENCHMARK_ID}_${MODETAG}_${CELL}"
export TASK_OUT_ROOT="$BENCH_ROOT/step3_gwasmeta/$MODETAG/cells/$CELL"
export RUN_DIR="$TASK_OUT_ROOT/$BENCH_MODE/run_$RUN_STAMP"
export CONFIG_PATH="$BENCH_ROOT/step3_gwasmeta/configs/${MODETAG}_${CELL}.json"
export STATUS_FILE="$BENCH_ROOT/step3_gwasmeta/status/${MODETAG}_${CELL}.json"
export FIGURE_DIR="$BENCH_ROOT/step3_gwasmeta/figures/$MODETAG/$CELL"
export STATUS_FIELDS="EXPERIMENT BENCHMARK_ID BENCH_MODE MODEL_KEY MODEL_TAG MODEL_LABEL MODEL_AXIS METHOD_KEY METHOD_LABEL repeat RUN_STAMP RUN_DIR"
export repeat="$REPEAT" TOP_K="${TOP_K:-2}"
export PROMPT="OnKoLoop 2026 benchmark. Generate paper-grounded, computationally testable cancer hypotheses from GWASMeta.pdf. Separate source claims, alternative mechanisms, confounders, decisive tests, known evidence, and speculation. Do not infer biological truth from model scores."
if [ "$BENCH_MODE" = paper+data ]; then
  test -s "$PUBLIC_DATA" || { echo "public data not staged by check job" >&2; exit 1; }
  export PROMPT="OnKoLoop 2026 paper-plus-data benchmark. Analyze GWASMeta.pdf with the fixed NHGRI-EBI GWAS Catalog table resolved from the paper. Relation labels separate source-publication recuration from phenotype-matched other publications; external comparison is not automatic independent replication. This is GWAS association data, not RNA-seq. Verify loci, effects and P values and assess cross-publication recurrence. Never substitute TCGA-LUAD or another cohort. Do not claim individual-level validation from curated rows; mark unavailable mechanistic tests inconclusive. Keep source claims, computed checks, literature context and speculation separate."
fi
activate_env
run_cell
