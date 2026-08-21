#!/usr/bin/env bash
# Produce manuscript figures from completed OnKoLoop artifacts.
# Run from the repository root or set ONKOLOOP to its absolute path.
set -euo pipefail

: "${ONKOLOOP:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
: "${HYPOTHESIS_JSON:?Set HYPOTHESIS_JSON to a paper-only hypotheses.json}"
: "${ANALYSIS_RUN_DIR:?Set ANALYSIS_RUN_DIR to one completed data+prompt run folder}"
: "${FIGURE_OUT_DIR:=$ONKOLOOP/outputs/runs/figures/manual}"
: "${PYTHON_BIN:=python3}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_matplotlib}"
mkdir -p "$MPLCONFIGDIR" "$FIGURE_OUT_DIR"

"$PYTHON_BIN" "$ONKOLOOP/generator/scripts/make_paper_figures.py" hypotheses \
  --input "$HYPOTHESIS_JSON" \
  --out-dir "$FIGURE_OUT_DIR"

"$PYTHON_BIN" "$ONKOLOOP/generator/scripts/make_paper_figures.py" analysis \
  --run-dir "$ANALYSIS_RUN_DIR" \
  --out-dir "$FIGURE_OUT_DIR"

# General architecture figure for the manuscript; not tied to any biological dataset.
"$PYTHON_BIN" "$ONKOLOOP/generator/scripts/make_onkoloop_workflow_figure.py" \
  --out-dir "$FIGURE_OUT_DIR"

echo "Figures written to: $FIGURE_OUT_DIR"
ls -lh "$FIGURE_OUT_DIR"/figure*.png "$FIGURE_OUT_DIR"/figure*.pdf
