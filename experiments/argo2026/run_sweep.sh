#!/usr/bin/env bash
# Run every model in models.tsv through run_one.sh, sharing one output root.
# Plain foreground driver, no PBS. Wrap in screen/tmux/nohup to survive a disconnect.
set -euo pipefail

: "${ARGO_BASE_URL:?export ARGO_BASE_URL=http://localhost:<port>/v1 first (see README.md)}"
: "${PAPER:?set PAPER=/path/to/paper.pdf}"
export ARGO_API_KEY="${ARGO_API_KEY:-placeholder}"  # any non-empty value works

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="${ONKOLOOP:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MODELS_TSV="${MODELS_TSV:-$SCRIPT_DIR/models.tsv}"
BENCH_MODE="${BENCH_MODE:-paper}"
ARGO_CONCURRENCY="${ARGO_CONCURRENCY:-2}"

BENCHMARK_ID="${BENCHMARK_ID:-argo2026_$(date +%Y%m%d_%H%M%S)}"
export RUN_ROOT="${RUN_ROOT:-$ONKOLOOP/outputs/argo2026/$BENCHMARK_ID}"
mkdir -p "$RUN_ROOT"
echo "BENCHMARK_ID: $BENCHMARK_ID"
echo "RUN_ROOT:     $RUN_ROOT"

MODEL_IDS=()
while IFS=$'\t' read -r model_id _label _notes; do
  case "$model_id" in ""|\#*) continue ;; esac
  MODEL_IDS+=("$model_id")
done < "$MODELS_TSV"

if test "${#MODEL_IDS[@]}" -eq 0; then
  echo "No models listed in $MODELS_TSV. Run check_argo.sh and populate it first." >&2
  exit 2
fi

echo "Models to benchmark: ${MODEL_IDS[*]}"

export ARGO_BASE_URL ARGO_API_KEY PAPER RUN_ROOT BENCH_MODE
export ONKOLOOP

printf '%s\n' "${MODEL_IDS[@]}" | \
  xargs -I{} -P "$ARGO_CONCURRENCY" \
  env ARGO_MODEL_ID={} bash "$SCRIPT_DIR/run_one.sh"

echo "ARGO2026_SWEEP: COMPLETE | $RUN_ROOT"
