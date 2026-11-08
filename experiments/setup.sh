#!/usr/bin/env bash
# ONE-SHOT SETUP — everything a fresh clone needs before running. Idempotent: each stage
# skips work already done, so re-running after an interruption is always safe.
#
#   bash experiments/setup.sh
#
# Default: Harmonizome mirror and public datasets (SKIP_PUBLIC_DATA=1 to skip datasets).
# Optional: SETUP_NEXTFLOW=1 installs Nextflow/nf-core; requires Java 17+.
# Optional: SETUP_CLAWBIO=1 checks ClawBio.
set -euo pipefail

export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SETUP_STAGES_DIR="$ONKOLOOP/experiments/setup_stages"

if [ "${SETUP_NEXTFLOW:-0}" = "1" ]; then
  if command -v module >/dev/null 2>&1; then
    module load "${JAVA_MODULE:-java}" 2>/dev/null || true
  fi
  bash "$SETUP_STAGES_DIR/00_setup_nextflow.sh"
  bash "$SETUP_STAGES_DIR/00_setup_nfcore_pipelines.sh"
else
  echo "Nextflow/nf-core skipped (set SETUP_NEXTFLOW=1 to install; requires Java 17+)"
fi

echo "== Harmonizome mirror + index =="
bash "$SETUP_STAGES_DIR/00_setup_harmonizome.sh"

echo
if [ "${SETUP_CLAWBIO:-0}" = "1" ]; then
  echo "== ClawBio check =="
  bash "$SETUP_STAGES_DIR/00_check_clawbio.sh" || echo "ClawBio check failed (non-fatal — local DE remains available)"
else
  echo "== ClawBio check skipped (set SETUP_CLAWBIO=1 to include) =="
fi

echo
if [ "${SKIP_PUBLIC_DATA:-0}" = "1" ]; then
  echo "== PART 2 public data skipped (SKIP_PUBLIC_DATA=1) =="
else
  echo "== PART 2: public datasets (non-fatal; re-run to resume) =="
  bash "$SETUP_STAGES_DIR/01_download_public_data.sh" || echo "Some public downloads failed (non-fatal) — re-run, or see list above"
fi

echo
echo "ONKOLOOP_SETUP: done. Next: bash run_onkoloop.sh --quick --paper manuscript/OnKoLoop_V2.pdf"
