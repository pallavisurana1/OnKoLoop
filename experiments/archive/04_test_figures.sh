#!/usr/bin/env bash
# Fast structural test of the publication-figure renderer; creates no persistent output.
set -euo pipefail

: "${ONKOLOOP:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${PYTHON_BIN:=python3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_matplotlib}"
mkdir -p "$MPLCONFIGDIR"

"$PYTHON_BIN" -m py_compile \
  "$ONKOLOOP/generator/onko_loop/llm.py" \
  "$ONKOLOOP/generator/onko_loop/orchestrator.py" \
  "$ONKOLOOP/generator/onko_loop/report.py" \
  "$ONKOLOOP/generator/scripts/make_paper_figures.py" \
  "$ONKOLOOP/generator/scripts/make_onkoloop_workflow_figure.py"
"$PYTHON_BIN" "$ONKOLOOP/generator/scripts/make_paper_figures.py" --self-test
WORKFLOW_TEST_DIR="$(mktemp -d)"
"$PYTHON_BIN" "$ONKOLOOP/generator/scripts/make_onkoloop_workflow_figure.py" --out-dir "$WORKFLOW_TEST_DIR"
test -s "$WORKFLOW_TEST_DIR/figure0_onkoloop_workflow.png"
rm -rf "$WORKFLOW_TEST_DIR"
