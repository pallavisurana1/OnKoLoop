#!/usr/bin/env bash
# Paper x model matrix sweep: submit one 01_paper_hypotheses.sh SLURM job per
# (paper, ollama-registry-model) combination. Run from the login node.
# ALWAYS dry-run first to review the matrix before burning GPU hours.
#
# Usage:
#   bash experiments/10_paper_model_matrix.sh \
#     --paper /scratch/suranap/papers/paper1.pdf \
#     --paper /scratch/suranap/papers/paper2.pdf \
#     --models nemotron-nano-30b-dgx,qwen3-14b-dgx,nemotron-nano-4b-dgx \
#     --dry-run
#
# Options:
#   --paper PATH        repeatable; each paper is crossed with every model
#   --models a,b,c      comma-separated registry keys from pipeline/models.yaml
#                       (default: nemotron-nano-30b-dgx,qwen3-14b-dgx,nemotron-nano-4b-dgx)
#   --backend NAME      BIOEXEC_ANALYSIS_BACKEND for all jobs (generic|local|clawbio|nextflow)
#   --supp PATH         optional supplementary PDF folded into EVERY job's retrieval index
#                       (use when sweeping one paper + its supplement across models)
#   --data PATH         optional PAPER_DATA passed to every job (enables paper+data mode,
#                       which is what actually exercises the nextflow DE backend)
#   --top-k N           hypotheses per run (default: script default)
#   --dry-run           print the matrix + manifest, submit nothing
#
# Each job writes under outputs/runs/model_sweep/<model>/ so per-model artifacts never
# collide; compare runs afterwards with generator/scripts/audit_manuscript_runs.py or by
# diffing generator/hypotheses.json across model directories.
#
# NOTE: registry keys map to ollama tags in pipeline/models.yaml (e.g. qwen3-14b-dgx ->
# qwen3:14b). Tags must already be pulled into $OLLAMA_MODELS on the GPU nodes; a job
# whose tag is missing fails fast at the model probe rather than hanging.
set -euo pipefail

: "${ONKOLOOP:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PAPERS=()
MODELS="nemotron-nano-30b-dgx,qwen3-14b-dgx,nemotron-nano-4b-dgx"
BACKEND=""
SUPP=""
DATA=""
TOP_K=""
DRY_RUN=0
MANIFEST="$ONKOLOOP/outputs/model_matrix_manifest_$(date +%y%m%d_%H%M%S).tsv"

while [ $# -gt 0 ]; do
  case "$1" in
    --paper) PAPERS+=("$2"); shift 2;;
    --supp) SUPP="$2"; shift 2;;
    --models) MODELS="$2"; shift 2;;
    --backend) BACKEND="$2"; shift 2;;
    --data) DATA="$2"; shift 2;;
    --top-k) TOP_K="$2"; shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    --manifest) MANIFEST="$2"; shift 2;;
    *) echo "Unknown argument: $1" >&2; exit 1;;
  esac
done
[ "${#PAPERS[@]}" -gt 0 ] || { echo "Usage: $0 --paper <pdf> [--paper <pdf> ...] [--models a,b,c] [--dry-run]" >&2; exit 1; }
for P in "${PAPERS[@]}"; do
  [ -s "$P" ] || { echo "[MATRIX] ERROR: paper not found or empty: $P" >&2; exit 1; }
done
if [ -n "$DATA" ] && [ ! -s "$DATA" ]; then
  echo "[MATRIX] ERROR: --data file not found: $DATA" >&2; exit 1
fi
if [ -n "$SUPP" ] && [ ! -s "$SUPP" ]; then
  echo "[MATRIX] ERROR: --supp file not found: $SUPP" >&2; exit 1
fi
case "${BACKEND:-generic}" in generic|local|clawbio|nextflow) ;; *)
  echo "[MATRIX] ERROR: --backend must be generic|local|clawbio|nextflow" >&2; exit 1;; esac

# validate model keys against the registry before submitting anything
IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
for M in "${MODEL_LIST[@]}"; do
  grep -Eq "^  ${M}:" "$ONKOLOOP/pipeline/models.yaml" \
    || { echo "[MATRIX] ERROR: model key '$M' not in pipeline/models.yaml" >&2; exit 1; }
done

mkdir -p "$(dirname "$MANIFEST")"
printf 'model\tpaper\tbackend\toutput_root\tstatus\n' > "$MANIFEST"

TOTAL=0
SUBMITTED=0
for M in "${MODEL_LIST[@]}"; do
  SAFE_M="$(echo "$M" | tr -c 'a-zA-Z0-9' '_' | sed 's/_*$//')"
  OUTPUT_ROOT="$ONKOLOOP/outputs/runs/model_sweep/$SAFE_M"
  for P in "${PAPERS[@]}"; do
    TOTAL=$((TOTAL + 1))
    TAG="$(basename "${P%.pdf}" | tr -c 'a-zA-Z0-9' '_' | sed 's/_*$//')"
    echo "[MATRIX] model=$M  paper=$P  backend=${BACKEND:-generic}  out=$OUTPUT_ROOT"
    if [ "$DRY_RUN" -eq 1 ]; then
      printf '%s\t%s\t%s\t%s\tdry_run_only\n' "$M" "$P" "${BACKEND:-generic}" "$OUTPUT_ROOT" >> "$MANIFEST"
      continue
    fi
    EXPORTS="ALL,PAPER=$P,MODEL=$M,OUTPUT_ROOT=$OUTPUT_ROOT"
    [ -n "$BACKEND" ] && EXPORTS="$EXPORTS,BIOEXEC_ANALYSIS_BACKEND=$BACKEND"
    [ -n "$SUPP" ]    && EXPORTS="$EXPORTS,SUPP=$SUPP"
    [ -n "$DATA" ]    && EXPORTS="$EXPORTS,PAPER_DATA=$DATA"
    [ -n "$TOP_K" ]   && EXPORTS="$EXPORTS,TOP_K=$TOP_K"
    JOB_ID=$(sbatch --parsable \
      --job-name="onko_${SAFE_M}_${TAG}" \
      --export="$EXPORTS" \
      "$ONKOLOOP/experiments/01_paper_hypotheses.sh")
    SUBMITTED=$((SUBMITTED + 1))
    printf '%s\t%s\t%s\t%s\tsubmitted_job_%s\n' "$M" "$P" "${BACKEND:-generic}" "$OUTPUT_ROOT" "$JOB_ID" >> "$MANIFEST"
  done
done

echo "[MATRIX] ${#MODEL_LIST[@]} model(s) x ${#PAPERS[@]} paper(s) = $TOTAL run(s); manifest: $MANIFEST"
if [ "$DRY_RUN" -eq 1 ]; then
  echo "[MATRIX] DRY RUN — nothing submitted. Review $MANIFEST, then rerun without --dry-run."
else
  echo "[MATRIX] submitted $SUBMITTED SLURM job(s). Track with: squeue -u \$USER"
  echo "[MATRIX] per-model artifacts: outputs/runs/model_sweep/<model>/paper*/run_*/"
fi
