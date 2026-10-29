#!/usr/bin/env bash
# Submit one PBS job per model in models.tsv. Each needs its own GPU allocation.
set -euo pipefail

: "${PAPER:?set PAPER=/path/to/paper.pdf}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="${ONKOLOOP:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MODELS_TSV="${MODELS_TSV:-$SCRIPT_DIR/models.tsv}"

BENCHMARK_ID="${BENCHMARK_ID:-polaris2026_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ONKOLOOP/outputs/polaris2026/$BENCHMARK_ID}"
mkdir -p "$RUN_ROOT"
echo "BENCHMARK_ID: $BENCHMARK_ID"
echo "RUN_ROOT:     $RUN_ROOT"

while IFS=$'\t' read -r ollama_tag label registry_key; do
  case "$ollama_tag" in ""|\#*) continue ;; esac
  slug="$(tr ':/. ' '____' <<<"$ollama_tag" | tr -cd '[:alnum:]_-')"
  echo "Submitting: $registry_key ($ollama_tag / $label)"
  qsub -N "onko_${slug}" \
    -v "ONKOLOOP=$ONKOLOOP,POLARIS_MODEL_TAG=$ollama_tag,POLARIS_REGISTRY_KEY=$registry_key,PAPER=$PAPER,RUN_ROOT=$RUN_ROOT,POLARIS_RUN_STAMP=${BENCHMARK_ID}_${slug}" \
    "$SCRIPT_DIR/run_one.pbs"
done < "$MODELS_TSV"

echo "Submitted. Track with: qstat -u \$USER"
echo "Once all jobs complete, compare with:"
echo "  python3 $ONKOLOOP/experiments/argo_2026/compare_argo_models.py --root $RUN_ROOT --models-tsv $MODELS_TSV --out-dir $RUN_ROOT/comparison"
