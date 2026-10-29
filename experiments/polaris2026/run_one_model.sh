#!/usr/bin/env bash
# Submit a single model from models.tsv as one PBS job. Useful for a first test before
# running the full sweep. Usage: PAPER=/path/to/paper.pdf bash run_one_model.sh qwen2.5:32b
set -euo pipefail

: "${PAPER:?set PAPER=/path/to/paper.pdf}"
MODEL_TAG="${1:?usage: PAPER=/path/to/paper.pdf bash run_one_model.sh <ollama_tag from models.tsv>}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="${ONKOLOOP:-$(cd "$SCRIPT_DIR/../.." && pwd)}"

REGISTRY_KEY="$(awk -F'\t' -v tag="$MODEL_TAG" '$1==tag {print $3}' "$SCRIPT_DIR/models.tsv")"
test -n "$REGISTRY_KEY" || { echo "Model '$MODEL_TAG' not found in models.tsv" >&2; exit 2; }

qsub -v "ONKOLOOP=$ONKOLOOP,POLARIS_MODEL_TAG=$MODEL_TAG,POLARIS_REGISTRY_KEY=$REGISTRY_KEY,PAPER=$PAPER" \
  "$SCRIPT_DIR/run_one.pbs"

echo "Submitted. Track with: qstat -u \$USER"
