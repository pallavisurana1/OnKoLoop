#!/usr/bin/env bash
# One-time, idempotent staging of Harmonizome (local SQLite index) and the Biomni data lake
# (76 files from the public release bucket, with a sha256 manifest). Needs network.
set -euo pipefail

# sbatch runs a spooled copy of this file, so BASH_SOURCE is not the repo; prefer exported ONKOLOOP.
if [[ -n "${ONKOLOOP:-}" && -f "$ONKOLOOP/experiments/hpc/paths.sh" ]]; then
  SCRIPT_DIR="$ONKOLOOP/experiments/hpc"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
source "$SCRIPT_DIR/paths.sh"
PYTHON="$ONKOLOOP_ENV_PREFIX/bin/python"
test -x "$PYTHON" || { echo "Missing Python environment: $PYTHON" >&2; exit 1; }
export PYTHONPATH="$ONKOLOOP/pipeline${PYTHONPATH:+:$PYTHONPATH}"
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
mkdir -p "$BIOEXEC_HARMONIZOME" "$BIOEXEC_LAKE"
rc=0

# ---- Biomni data lake -------------------------------------------------------------------
LAKE_URL_BASE="${BIOMNI_LAKE_URL_BASE:-https://biomni-release.s3.amazonaws.com/data_lake}"
LAKE_MANIFEST="$BIOEXEC_LAKE/.urls.txt"
"$PYTHON" - "$LAKE_URL_BASE" > "$LAKE_MANIFEST" <<'PY'
import sys
from biomedical_executor.coscientist.lake_descriptions import LAKE_DESCRIPTIONS
for name in sorted(LAKE_DESCRIPTIONS):
    print(f"{sys.argv[1]}/{name}  {name}")
PY
echo "Staging $(wc -l < "$LAKE_MANIFEST") Biomni lake files into $BIOEXEC_LAKE"
if "$PYTHON" -m biomedical_executor.data.mirror_lake --dest "$BIOEXEC_LAKE" --from-manifest "$LAKE_MANIFEST" \
   && "$PYTHON" -m biomedical_executor.data.mirror_lake --dest "$BIOEXEC_LAKE" --verify; then
  echo "BIOMNI_LAKE_SETUP: PASS"
else
  echo "BIOMNI_LAKE_SETUP: FAIL (re-run; completed files are skipped)" >&2; rc=1
fi

# ---- Harmonizome ------------------------------------------------------------------------
if [[ -s "$BIOEXEC_HARMONIZOME/harmonizome.sqlite" ]] \
   && "$PYTHON" -m biomedical_executor.coscientist.harmonizome status --root "$BIOEXEC_HARMONIZOME" >/dev/null 2>&1; then
  echo "Harmonizome index already present."
else
  # HARMONIZOME_MODE=mirror (all datasets, large) or build (default compact dataset set).
  if [[ "${HARMONIZOME_MODE:-mirror}" == build ]]; then
    "$PYTHON" -m biomedical_executor.coscientist.harmonizome build --root "$BIOEXEC_HARMONIZOME" || rc=1
  else
    "$PYTHON" -m biomedical_executor.coscientist.harmonizome mirror \
      --root "$BIOEXEC_HARMONIZOME" --workers "${HARMONIZOME_WORKERS:-4}" || rc=1
  fi
fi
if [[ -s "$BIOEXEC_HARMONIZOME/harmonizome.sqlite" ]]; then
  "$PYTHON" -m biomedical_executor.coscientist.harmonizome status --root "$BIOEXEC_HARMONIZOME" \
    && echo "HARMONIZOME_SETUP: PASS" || rc=1
else
  echo "HARMONIZOME_SETUP: FAIL" >&2; rc=1
fi
exit "$rc"
