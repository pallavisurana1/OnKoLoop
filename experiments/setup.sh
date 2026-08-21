#!/usr/bin/env bash
# ONE-SHOT SETUP — everything a fresh clone needs before running. Idempotent: each stage
# skips work already done, so re-running after an interruption is always safe.
#
#   bash experiments/setup.sh
#
# Stages (granular scripts live in experiments/archive/, still individually runnable):
#   1. Nextflow engine     -> tools/nextflow          (pinned, offline, Java 17+ required)
#   2. Harmonizome mirror  -> $BIOEXEC_HARMONIZOME    (long the first time; resumes)
#   3. ClawBio check       -> optional, non-fatal     (skipped unless SETUP_CLAWBIO=1)
set -euo pipefail

export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ARCHIVE="$ONKOLOOP/experiments/archive"

echo "== 1/3 Nextflow engine =="
bash "$ARCHIVE/00_setup_nextflow.sh"

echo
echo "== 2/3 Harmonizome mirror + index =="
bash "$ARCHIVE/00_setup_harmonizome.sh"

echo
if [ "${SETUP_CLAWBIO:-0}" = "1" ]; then
  echo "== 3/3 ClawBio check =="
  bash "$ARCHIVE/00_check_clawbio.sh" || echo "ClawBio check failed (non-fatal — local/nextflow DE still work)"
else
  echo "== 3/3 ClawBio check skipped (set SETUP_CLAWBIO=1 to include) =="
fi

echo
echo "ONKOLOOP_SETUP: done. Next: sbatch experiments/run.sh (or bash experiments/archive/13_run_all_tests.sh for tests only)"
