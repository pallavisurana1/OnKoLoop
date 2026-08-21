#!/usr/bin/env bash
# Offline, synthetic integration test.  It never contacts a model, Europe PMC, or public data.
# If ClawBio is installed, the real rnaseq-de adapter is tested too.
set -euo pipefail

: "${ONKOLOOP:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${PYTHON_BIN:=python3}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_toy_matplotlib}"
mkdir -p "$MPLCONFIGDIR"

"$PYTHON_BIN" -m biomedical_executor.coscientist.test_toy_end_to_end
