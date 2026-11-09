#!/usr/bin/env bash
# Read-only readiness check. Run before submitting each analysis job.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/paths.sh"
PYTHON="$ONKOLOOP_ENV_PREFIX/bin/python"
export PYTHONDONTWRITEBYTECODE=1

failures=0
require_path() {
  if [[ ! -s "$1" ]]; then
    echo "MISSING: $1"
    failures=$((failures + 1))
  else
    echo "OK: $1"
  fi
}

require_path "$PYTHON"
require_path "$ONKO_OLLAMA_ROOT/bin/ollama"
require_path "$BIOEXEC_KG/nodes.parquet"
require_path "$BIOEXEC_KG/edges.parquet"
require_path "$BIOEXEC_KG_EXEC/nodes.parquet"
if [[ -e "$BIOEXEC_KG_EXEC/edges.parquet" ]]; then
  echo "ERROR: unexpected executor edges.parquet (executor subset must be identity-only)" >&2
  failures=$((failures + 1))
else
  echo "OK: executor subset has no edges.parquet (identity-only)"
fi

if [[ -x "$PYTHON" ]]; then
  PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" -c 'import fitz, onko_loop, biomedical_executor; print("OK: Python imports")' \
    || failures=$((failures + 1))
fi

if (( failures )); then
  echo "ONKOLOOP HPC CHECK: FAILED ($failures missing or invalid item(s))" >&2
  echo "Run experiments/hpc/setup.sh, then wait for the OptimusKG job and retry." >&2
  exit 1
fi

echo "ONKOLOOP HPC CHECK: SOFTWARE AND REQUIRED LOCAL KNOWLEDGE DATA READY"
echo "Selected model weights are checked again inside each allocated GPU job."
