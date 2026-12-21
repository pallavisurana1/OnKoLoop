#!/usr/bin/env bash
# Validate claims against databases, build tables, and make all manuscript figures
# from finished runs (login node is fine; no GPU).
#
#   bash experiments/manuscript2026/figures.sh [--human ratings.csv ...] [-- extra make_figures.py args]
# Output: $ONKO_HPC_ROOT/manuscript2026/tables and <repo>/manuscript/figures (override MS_FIG_OUT)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="$(cd "$HERE/../.." && pwd)"; export ONKOLOOP
source "$ONKOLOOP/experiments/hpc/paths.sh"
PY="$ONKOLOOP_ENV_PREFIX/bin/python"
export PYTHONPATH="$ONKOLOOP/generator" MPLBACKEND=Agg
RESULTS="${MS_RESULTS:-$ONKO_HPC_ROOT/manuscript2026/results}"
TABLES="${MS_TABLES:-$ONKO_HPC_ROOT/manuscript2026/tables}"
FIGS="${MS_FIG_OUT:-$ONKOLOOP/manuscript/figures}"
HUMAN=(); EXTRA=()
while [[ $# -gt 0 ]]; do case "$1" in
  --human) HUMAN+=(--human "$2"); shift 2 ;; --) shift; EXTRA=("$@"); break ;;
  *) echo "unknown option $1" >&2; exit 2 ;; esac; done
export BIOEXEC_KG BIOEXEC_HARMONIZOME
cd "$HERE"
PYTHONPATH="$ONKOLOOP/generator:$ONKOLOOP/pipeline" "$PY" validate_claims.py --results "$RESULTS" --out "$TABLES"
"$PY" collect.py tables --results "$RESULTS" --out "$TABLES" "${HUMAN[@]}"
"$PY" make_figures.py --tables "$TABLES" --out "$FIGS" "${EXTRA[@]}"
echo "Figures: $FIGS"
