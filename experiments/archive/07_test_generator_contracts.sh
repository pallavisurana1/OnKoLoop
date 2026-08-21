#!/usr/bin/env bash
# Offline unit/integration checks for claim cards, typed contracts, suitability gates, and graph artifacts.
set -euo pipefail
: "${ONKOLOOP:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${PYTHON_BIN:=python3}"
export PYTHONPATH="$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_generator_contracts}"
mkdir -p "$MPLCONFIGDIR"
"$PYTHON_BIN" -m py_compile "$ONKOLOOP/generator/onko_loop/"*.py
"$PYTHON_BIN" -m onko_loop.test_claim_comparison
