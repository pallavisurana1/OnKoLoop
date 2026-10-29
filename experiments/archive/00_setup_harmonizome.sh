#!/usr/bin/env bash
# Mirror every current non-archived Harmonizome 3.0 dataset and every advertised artifact.
# Safe to re-run: completed downloads are cached and the searchable edge index is rebuilt with
# SHA-256 provenance. Expect substantially more storage than the compact searchable SQLite index.
set -euo pipefail

export ONKOLOOP="${ONKOLOOP:-/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
export BIOEXEC_HARMONIZOME="${BIOEXEC_HARMONIZOME:-/scratch/suranap/hypoloop_data/harmonizome}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"

eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu

mkdir -p "$BIOEXEC_HARMONIZOME"
python -m biomedical_executor.coscientist.harmonizome mirror \
  --root "$BIOEXEC_HARMONIZOME" --workers "${HARMONIZOME_WORKERS:-4}"

python -m biomedical_executor.coscientist.harmonizome status \
  --root "$BIOEXEC_HARMONIZOME"
python -m biomedical_executor.coscientist.harmonizome query \
  --root "$BIOEXEC_HARMONIZOME" --genes CHMP4C HNF1B TIPARP --limit 3 \
  --concepts "ovarian cancer DNA repair ESCRT"

echo "HARMONIZOME_SETUP: PASS"
echo "Add this to OnKoLoop jobs:"
echo "export BIOEXEC_HARMONIZOME=$BIOEXEC_HARMONIZOME"
