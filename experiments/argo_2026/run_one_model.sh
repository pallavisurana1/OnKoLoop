#!/usr/bin/env bash
# Run a single model through the Argo benchmark. Useful for a first test before running
# the full sweep. Usage: PAPER=/path/to/paper.pdf bash run_one_model.sh argo:gpt-5
set -euo pipefail

: "${PAPER:?set PAPER=/path/to/paper.pdf}"
MODEL_ID="${1:?usage: PAPER=/path/to/paper.pdf bash run_one_model.sh <argo model id>}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGO_MODEL_ID="$MODEL_ID" PAPER="$PAPER" bash "$SCRIPT_DIR/run_one.sh"
