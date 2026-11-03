#!/usr/bin/env bash
set -euo pipefail

# Reproducible one-command paper -> claims -> hypotheses -> journal artifacts workflow.
# Usage:
#   ./run_help.sh manuscript/IsoTumorEx.pdf
#   ./run_help.sh manuscript/paper1.pdf manuscript/paper2.pdf

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 PAPER.pdf [SECOND_PAPER.pdf]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER_ONE="$1"
PAPER_TWO="${2:-}"
MODEL="${MODEL:-qwen3:32b}"
MODEL_PROFILE="${MODEL_PROFILE:-local_open_weight}"
CHUNK_CHARS="${CHUNK_CHARS:-12000}"
INTERNET="${INTERNET:-0}"
STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/paper_run_$STAMP}"
ANALYSIS_JSON="$OUT_DIR/paper_analysis.json"
ONKOLOOP_DIR="$OUT_DIR/onkoloop"
SUBMISSION_DIR="$OUT_DIR/journal_submission"

export PYTHONPATH="$ROOT/generator${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"

echo "[1/3] Extracting claims and generating hypotheses with $MODEL"
EXTRACT_ARGS=(
  --paper "$ROOT/$PAPER_ONE"
  --model "$MODEL"
  --chunk-chars "$CHUNK_CHARS"
  --output "$ANALYSIS_JSON"
)
if [[ -n "$PAPER_TWO" ]]; then
  EXTRACT_ARGS+=(--paper "$ROOT/$PAPER_TWO")
fi
python3 "$ROOT/generator/scripts/try_paper_extraction.py" "${EXTRACT_ARGS[@]}"

echo "[2/3] Running OnKoLoop validation, evidence, scoring, and reports"
RUN_ARGS=(
  run
  --paper-analysis "$ANALYSIS_JSON"
  --mode paper_only
  --model-profile "$MODEL_PROFILE"
  --out-dir "$ONKOLOOP_DIR"
)
if [[ "$INTERNET" == "1" ]]; then
  RUN_ARGS+=(--internet)
else
  RUN_ARGS+=(--no-internet)
fi
python3 -m onko_loop.cli "${RUN_ARGS[@]}"

echo "[3/3] Building journal tables and PNG plots"
python3 "$ROOT/generator/scripts/make_submission_artifacts.py" \
  --run "$ONKOLOOP_DIR/hypotheses.json" \
  --out-dir "$SUBMISSION_DIR"

cat <<EOF

Completed paper run:
  Analysis JSON:       $ANALYSIS_JSON
  OnKoLoop outputs:    $ONKOLOOP_DIR
  Journal artifacts:   $SUBMISSION_DIR
  PNG figures:         $SUBMISSION_DIR/figures
EOF
