#!/usr/bin/env bash
# Offline contract test for the Nextflow DE route (no nextflow/java required):
# capability routing, adapter argument passing via a stub launcher, artifact layout,
# output remapping, and the Ensembl_ID input-sniffer regression. If the local Nextflow
# launcher IS installed (00_setup_nextflow.sh), it additionally runs the real engine on
# the seeded toy fixture.
set -euo pipefail
: "${ONKOLOOP:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${PYTHON_BIN:=python3}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_nextflow_test}"
mkdir -p "$MPLCONFIGDIR"

"$PYTHON_BIN" -m biomedical_executor.coscientist.test_nextflow_backend

if [ -x "$ONKOLOOP/tools/nextflow" ]; then
  echo "[NEXTFLOW-TEST] local launcher found; running the real engine on the toy fixture"
  # shellcheck disable=SC1091
  [ -f "$ONKOLOOP/tools/nextflow.env" ] && source "$ONKOLOOP/tools/nextflow.env"
  "$ONKOLOOP/tools/nextflow" run "$ONKOLOOP/nextflow/main.nf" -profile test \
    --outdir "$ONKOLOOP/nextflow/results_test"
  test -s "$ONKOLOOP/nextflow/results_test/de/deseq2_results.tsv"
  grep -q '"method"' "$ONKOLOOP/nextflow/results_test/de/local_de_manifest.json"
  echo "[NEXTFLOW-TEST] real-engine toy run OK: nextflow/results_test/"
else
  echo "[NEXTFLOW-TEST] tools/nextflow not installed; stub-launcher contract test only." \
       "Run experiments/00_setup_nextflow.sh for the full engine test."
fi
