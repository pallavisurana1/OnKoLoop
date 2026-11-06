#!/usr/bin/env bash
# ONE-SHOT SETUP — everything a fresh clone needs before running. Idempotent: each stage
# skips work already done, so re-running after an interruption is always safe.
#
#   bash experiments/setup.sh
#
# Stages (granular scripts live in experiments/setup_stages/, still individually runnable):
#   1. Nextflow engine     -> tools/nextflow          (pinned, offline, Java 17+ required)
#   2. nf-core pipelines   -> $PIPELINES_DIR          (pinned set; PIPELINE_SET=all for every
#                             released nf-core pipeline — any of them is then runnable via
#                             `python -m biomedical_executor.coscientist.nf_pipelines`)
#   3. Harmonizome mirror  -> $BIOEXEC_HARMONIZOME    (long the first time; resumes)
#   4. ClawBio check       -> optional, non-fatal     (skipped unless SETUP_CLAWBIO=1)
#   PART 2 (public data)   -> $PUBLIC_DATA_DIR        (cBioPortal, ClinVar, GTEx, HPA, SciFact;
#                             default $ONKOLOOP/data/public; SKIP_PUBLIC_DATA=1 to skip;
#                             standalone: bash experiments/setup_stages/01_download_public_data.sh)
set -euo pipefail

export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ARCHIVE="$ONKOLOOP/experiments/setup_stages"

# Nextflow needs Java 17+; module loads don't persist between shells, so load here.
# Override the module name with JAVA_MODULE=<exact name from `module avail java`>.
if ! java -version 2>&1 | grep -qE 'version "(1[7-9]|[2-9][0-9])'; then
  if command -v module >/dev/null 2>&1; then
    module load "${JAVA_MODULE:-java}" 2>/dev/null || true
  fi
  java -version 2>&1 | grep -qE 'version "(1[7-9]|[2-9][0-9])' \
    || echo "WARNING: Java 17+ still not on PATH — set JAVA_MODULE=<name> (see: module avail java)"
fi

echo "== 1/4 Nextflow engine =="
bash "$ARCHIVE/00_setup_nextflow.sh"

echo
echo "== 2/4 nf-core pipelines (PIPELINE_SET=${PIPELINE_SET:-pinned}) =="
bash "$ARCHIVE/00_setup_nfcore_pipelines.sh"

echo
echo "== 3/4 Harmonizome mirror + index =="
bash "$ARCHIVE/00_setup_harmonizome.sh"

echo
if [ "${SETUP_CLAWBIO:-0}" = "1" ]; then
  echo "== 4/4 ClawBio check =="
  bash "$ARCHIVE/00_check_clawbio.sh" || echo "ClawBio check failed (non-fatal — local/nextflow DE still work)"
else
  echo "== 4/4 ClawBio check skipped (set SETUP_CLAWBIO=1 to include) =="
fi

echo
if [ "${SKIP_PUBLIC_DATA:-0}" = "1" ]; then
  echo "== PART 2 public data skipped (SKIP_PUBLIC_DATA=1) =="
else
  echo "== PART 2: public datasets (non-fatal; re-run to resume) =="
  bash "$ARCHIVE/01_download_public_data.sh" || echo "Some public downloads failed (non-fatal) — re-run, or see list above"
fi

echo
echo "ONKOLOOP_SETUP: done. Next: bash run_onkoloop.sh --quick --paper manuscript/OnKoLoop_V2.pdf"