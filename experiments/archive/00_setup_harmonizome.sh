#!/usr/bin/env bash
# Mirror a bounded cancer-focused Harmonizome subset by default. Set
# HARMONIZOME_PROFILE=all to mirror every current dataset and advertised artifact.
# Safe to re-run: completed downloads are cached and indexed with SHA-256 provenance.
set -euo pipefail

export ONKOLOOP="${ONKOLOOP:-/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
export BIOEXEC_HARMONIZOME="${BIOEXEC_HARMONIZOME:-/scratch/suranap/hypoloop_data/harmonizome}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"

eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu

mkdir -p "$BIOEXEC_HARMONIZOME"
if [ "${HARMONIZOME_PROFILE:-cancer}" = "all" ]; then
  python -m biomedical_executor.coscientist.harmonizome mirror \
    --root "$BIOEXEC_HARMONIZOME" --workers "${HARMONIZOME_WORKERS:-4}"
else
  python -m biomedical_executor.coscientist.harmonizome mirror \
    --root "$BIOEXEC_HARMONIZOME" --profile cancer \
    --workers "${HARMONIZOME_WORKERS:-4}"
fi

python -m biomedical_executor.coscientist.harmonizome status \
  --root "$BIOEXEC_HARMONIZOME"
python -m biomedical_executor.coscientist.harmonizome query \
  --root "$BIOEXEC_HARMONIZOME" --genes CHMP4C HNF1B TIPARP --limit 3 \
  --concepts "ovarian cancer DNA repair ESCRT"

echo "HARMONIZOME_SETUP: PASS"
echo "Add this to OnKoLoop jobs:"
echo "export BIOEXEC_HARMONIZOME=$BIOEXEC_HARMONIZOME"
