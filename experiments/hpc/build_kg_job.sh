#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/paths.sh"
PYTHON="$ONKOLOOP_ENV_PREFIX/bin/python"
test -x "$PYTHON" || { echo "Missing Python environment: $PYTHON" >&2; exit 1; }

mkdir -p "$OPTIMUSKG_CACHE_DIR" "$ONKO_DATA_ROOT/kg_full"
export PYTHONPATH="$ONKOLOOP/pipeline${PYTHONPATH:+:$PYTHONPATH}"

if [[ -s "$BIOEXEC_KG/nodes.parquet" \
   && -s "$BIOEXEC_KG/edges.parquet" \
   && -s "$BIOEXEC_KG_EXEC/nodes.parquet" \
   && ! -e "$BIOEXEC_KG_EXEC/edges.parquet" ]]; then
  echo "OptimusKG subsets already exist; nothing to rebuild."
  exit 0
fi

"$PYTHON" -m biomedical_executor.data.kg_from_optimuskg \
  --out "$ONKO_DATA_ROOT/kg_full"
"$PYTHON" -m biomedical_executor.tools.kg_subset \
  --source "$ONKO_DATA_ROOT/kg_full" \
  --out "$ONKO_DATA_ROOT/kg_subsets"

test -s "$BIOEXEC_KG/nodes.parquet"
test -s "$BIOEXEC_KG/edges.parquet"
test -s "$BIOEXEC_KG_EXEC/nodes.parquet"
test ! -e "$BIOEXEC_KG_EXEC/edges.parquet"
echo "OPTIMUSKG_SETUP: PASS"
