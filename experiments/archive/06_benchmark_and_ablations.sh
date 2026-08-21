#!/usr/bin/env bash
# Offline structural benchmark: mock LLM, no model endpoint, public data, or network access.
set -euo pipefail
: "${ONKOLOOP:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${PYTHON_BIN:=python3}"
export PYTHONPATH="$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
OUT_DIR="${OUT_DIR:-$ONKOLOOP/outputs/benchmarks/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"
"$PYTHON_BIN" -m onko_loop.benchmark --out-dir "$OUT_DIR"
echo "Benchmark artifacts: $OUT_DIR"
