#!/usr/bin/env bash
# One-time, idempotent setup of the shared OnKoLoop Python environment on Polaris.
# Run experiments/setup.sh afterward only if paper+data/Nextflow workflows are needed.
set -euo pipefail

ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PREFIX="${ONKOLOOP_ENV_PREFIX:-/lus/grand/projects/GeomicVar/envs/onkoloop}"

umask 0002  # keep shared files group-writable

module use /soft/modulefiles
module load "${ONKO_CONDA_MODULE:-conda}"

if conda env list 2>/dev/null | awk '{print $1}' | grep -qxF "$PREFIX"; then
  echo "Environment already exists at $PREFIX, skipping create."
else
  echo "Creating $PREFIX from $ONKOLOOP/environment.yml ..."
  # conda env create, not mamba: mamba's parallel extractor segfaults under heavy
  # login-node load. Plain conda is slower but doesn't crash.
  conda env create -p "$PREFIX" -f "$ONKOLOOP/environment.yml"
fi

echo "Installing generator/ (editable) into $PREFIX ..."
conda run -p "$PREFIX" pip install -e "$ONKOLOOP/generator"

cat <<EOF

Done. For the team to use this environment:

  module use /soft/modulefiles
  module load conda
  conda activate $PREFIX
  export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator\${PYTHONPATH:+:\$PYTHONPATH}"

Next (optional, only if paper+data/Nextflow workflows are needed):
  bash $ONKOLOOP/experiments/setup.sh
EOF
