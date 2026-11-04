#!/usr/bin/env bash
# OnKoLoop one-command setup for a fresh clone (any Linux/HPC login node with internet).
#
#   bash setup.sh                    # env + packages + Biomni + Nextflow/Harmonizome (API-first: no bulk data)
#   bash setup.sh --with-models      # also install Ollama and pull the models in steps/models.tsv
#   bash setup.sh --with-bulk-data   # also download bulk public datasets (cBioPortal, ClinVar, dbSNP, GTEx, HPA); tens of GB
#   bash setup.sh --minimal          # conda env + Python packages only
#   bash setup.sh --check            # just report what is installed
#
# Locations (override with environment variables):
#   TOOLS=<dir>        where env, ollama, models, data live   (default: $HOME/onkoloop_tools)
#   CONDA_SH=<path>    conda.sh to use                          (default: auto-detected)
# Choices are saved to ./config.local.sh, which steps/common.sh reads, so later runs reuse them.
# Idempotent: safe to re-run after an interruption.
set -uo pipefail
ONKOLOOP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; export ONKOLOOP
TOOLS="${TOOLS:-$HOME/onkoloop_tools}"; export TOOLS
WITH_MODELS=0; WITH_BULK=0; MINIMAL=0; CHECK=0
for a in "$@"; do case "$a" in
  --with-models) WITH_MODELS=1;; --with-bulk-data) WITH_BULK=1;; --minimal) MINIMAL=1;; --check) CHECK=1;;
  -h|--help) sed -n 2,14p "$0"; exit 0;; *) echo "unknown option $a (see --help)"; exit 2;; esac; done
step() { echo; echo "== $* =="; }
warn() { echo "  WARNING: $*"; }
mkdir -p "$TOOLS"

# ---- 1. conda -------------------------------------------------------------------------------
find_conda_sh() {
  [ -n "${CONDA_SH:-}" ] && [ -f "$CONDA_SH" ] && { echo "$CONDA_SH"; return; }
  if command -v conda >/dev/null 2>&1; then
    local r; r="$(conda info --base 2>/dev/null)"
    [ -f "$r/etc/profile.d/conda.sh" ] && { echo "$r/etc/profile.d/conda.sh"; return; }
  fi
  local p; for p in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" /opt/conda; do
    [ -f "$p/etc/profile.d/conda.sh" ] && { echo "$p/etc/profile.d/conda.sh"; return; }
  done
}
ENV_DIR="${ONKO_ENV:-$TOOLS/envs/onkoloop}"
CONDA_SH="$(find_conda_sh)"; export CONDA_SH ONKO_ENV="$ENV_DIR"

if [ "$CHECK" = 1 ]; then
  step "check"
  echo "  repo          $ONKOLOOP"; echo "  TOOLS         $TOOLS"
  echo "  conda.sh      ${CONDA_SH:-MISSING}"; echo "  env           $([ -d "$ENV_DIR" ] && echo "$ENV_DIR" || echo "MISSING $ENV_DIR")"
  [ -f "$ONKOLOOP/steps/step0_setup/find_resources.sh" ] && bash "$ONKOLOOP/steps/step0_setup/find_resources.sh"
  exit 0
fi

step "1/6 conda environment ($ENV_DIR)"
if [ -z "$CONDA_SH" ]; then
  cat <<MSG
  No conda found. Install Miniforge once, then re-run:
    curl -L -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash /tmp/miniforge.sh -b -p \$HOME/miniforge3
MSG
  exit 1
fi
set +u; source "$CONDA_SH"; set -u
if [ -d "$ENV_DIR" ]; then echo "  exists; updating from environment.yml"; conda env update -q -p "$ENV_DIR" -f "$ONKOLOOP/environment.yml" || warn "env update reported errors"
else mkdir -p "$(dirname "$ENV_DIR")"; conda env create -q -p "$ENV_DIR" -f "$ONKOLOOP/environment.yml" || { echo "env creation failed"; exit 1; }; fi
set +u; conda activate "$ENV_DIR"; set -u

step "2/6 Python packages"
pip install -q -e "$ONKOLOOP/generator" 2>&1 | tail -2 || warn "generator install reported errors"
pip install -q lifelines 2>&1 | tail -1   # survival library that LLM-written analysis code commonly imports
python -c "import onko_loop, pandas, scipy, fitz; print('  imports OK')" || warn "core imports failed"

# ---- save config so every later step (steps/common.sh) finds the same locations ---------------
cat > "$ONKOLOOP/config.local.sh" <<CFG
# written by setup.sh on $(date +%F); safe to edit
export TOOLS="$TOOLS"
export CONDA_SH="$CONDA_SH"
export ONKO_ENV="$ENV_DIR"
export PUBLIC_DATA_DIR="\${PUBLIC_DATA_DIR:-$TOOLS/data/public}"
export API_CACHE_DIR="\${API_CACHE_DIR:-$TOOLS/data/api_cache}"
CFG
grep -qx "config.local.sh" "$ONKOLOOP/.gitignore" 2>/dev/null || echo "config.local.sh" >> "$ONKOLOOP/.gitignore"
mkdir -p "$TOOLS/data/api_cache"
echo "  saved $ONKOLOOP/config.local.sh"

if [ "$MINIMAL" = 1 ]; then echo; echo "ONKOLOOP_SETUP (minimal): done."; exit 0; fi

# ---- 3. Biomni database tools -----------------------------------------------------------------
step "3/6 Biomni database tools (query_* tools)"
bash "$ONKOLOOP/steps/step0_setup/install_biomni.sh" || warn "Biomni install failed; re-run alone: bash steps/step0_setup/install_biomni.sh"

# ---- 4. Nextflow, nf-core, Harmonizome (+ optional bulk public data) --------------------------
step "4/6 Nextflow, nf-core pipelines, Harmonizome mirror"
export BIOEXEC_HARMONIZOME="${BIOEXEC_HARMONIZOME:-$TOOLS/data/harmonizome}"
if [ "$WITH_BULK" = 1 ]; then export SKIP_PUBLIC_DATA=0 ASSUME_YES=1 PUBLIC_DATA_DIR="$TOOLS/data/public"
else export SKIP_PUBLIC_DATA=1; fi
bash "$ONKOLOOP/experiments/setup.sh" || warn "experiments/setup.sh reported errors (Java 17+? try: module load java)"
[ "$WITH_BULK" = 1 ] || echo "  bulk public datasets skipped (API-first). Add them any time: bash setup.sh --with-bulk-data"

# ---- 5. Ollama + models (optional) ------------------------------------------------------------
step "5/6 Ollama and models"
if [ "$WITH_MODELS" = 1 ]; then
  export PATH="$TOOLS/ollama/bin:$PATH"; export OLLAMA_MODELS="${OLLAMA_MODELS:-$TOOLS/ollama_models}"
  if ! command -v ollama >/dev/null; then
    mkdir -p "$TOOLS/ollama"; echo "  installing Ollama into $TOOLS/ollama"
    curl -fL --retry 3 https://ollama.com/download/ollama-linux-amd64.tgz | tar -xz -C "$TOOLS/ollama" || warn "Ollama download failed (URL unchecked)"
  fi
  if command -v ollama >/dev/null; then
    export OLLAMA_HOST=127.0.0.1:$((20000 + RANDOM % 20000))
    ollama serve >/tmp/onko_setup_ollama.log 2>&1 & OPID=$!; sleep 8
    awk -F'\t' 'NF && $1 !~ /^#/ {print $2}' "$ONKOLOOP/steps/models.tsv" | sort -u | while read -r m; do echo "  pull $m"; ollama pull "$m" || warn "could not pull $m"; done
    kill "$OPID" 2>/dev/null
  fi
else
  echo "  skipped. To install Ollama and pull the study models (large): bash setup.sh --with-models"
fi

# ---- 6. report --------------------------------------------------------------------------------
step "6/6 status"
bash "$ONKOLOOP/steps/step0_setup/find_resources.sh" 2>&1 | tail -25
cat <<NEXT

ONKOLOOP_SETUP: done.
  Next:  sbatch steps/step0_setup/run.sh        # full check on a compute node (needs GPUs + models)
         bash steps/submit_all.sh               # run the whole study
  Using your own papers? put PDFs under manuscript/ (see steps/README.md).
NEXT
