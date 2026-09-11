#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_check
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_check_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_check_%j.err

# Verify the exact environment used by the GWASMeta paper-only and paper+data jobs.
# This script does not perform a scientific analysis.
set -euo pipefail

export ONKOLOOP=/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop
export PAPER="$ONKOLOOP/inputs/papers/GWASMeta.pdf"
export PUBLIC_DATA_CACHE="$ONKOLOOP/outputs/public_data/cache"
export CHECK_DATA_DIR="$ONKOLOOP/outputs/public_data/gwasmeta/check_${SLURM_JOB_ID:-manual}"

export MAMBA_ROOT_PREFIX=/scratch/suranap/micromamba
export PATH="/scratch/suranap/ollama_bin/bin:$PATH"
export OLLAMA_MODELS=/scratch/suranap/ollama/models
OLLAMA_PORT_SEED="${SLURM_JOB_ID:-$$}"
export OLLAMA_PORT="${OLLAMA_PORT:-$((20000 + OLLAMA_PORT_SEED % 20000))}"
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export EXECUTOR_LLM_BACKEND=ollama
export EXECUTOR_LLM=nemotron-nano-30b-dgx
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_KG_EXEC=/scratch/suranap/hypoloop_data/kg_subsets/executor
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
export BIOEXEC_ANALYSIS_BACKEND=generic
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/onkoloop_check_matplotlib_${SLURM_JOB_ID:-manual}"

mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR"
echo "SLURM isolation: job=${SLURM_JOB_ID:-manual} restart=${SLURM_RESTART_COUNT:-0} ollama=$OLLAMA_HOST"

eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"

require_file() {
  local path="$1"
  test -s "$path" || {
    echo "Required file is missing or empty: $path" >&2
    exit 1
  }
}

require_dir() {
  local path="$1"
  test -d "$path" || {
    echo "Required directory is missing: $path" >&2
    exit 1
  }
}

require_dir "$ONKOLOOP"
require_file "$PAPER"
require_file "$ONKOLOOP/generator/configs/gwasmeta_single_model.json"
require_file "$ONKOLOOP/generator/scripts/resolve_paper_public_data.py"
require_dir "$BIOEXEC_KG"
require_dir "$BIOEXEC_KG_EXEC"
require_dir "$BIOEXEC_LAKE"
require_dir "$BIOEXEC_HARMONIZOME"
require_file "$BIOEXEC_HARMONIZOME/harmonizome.sqlite"

command -v python >/dev/null
command -v ollama >/dev/null
command -v nvidia-smi >/dev/null
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

OLLAMA_PID=""
cleanup_ollama() {
  if test -n "$OLLAMA_PID" && kill -0 "$OLLAMA_PID" 2>/dev/null; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup_ollama EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

probe_ollama='import os, sys, urllib.request
try:
    response = urllib.request.urlopen("http://" + os.environ["OLLAMA_HOST"] + "/api/tags", timeout=3)
    sys.exit(0 if response.status == 200 else 1)
except Exception:
    sys.exit(1)'

if ! python -c "$probe_ollama"; then
  ollama serve >"/tmp/ollama_check_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 30); do
    sleep 1
    python -c "$probe_ollama" && break
  done
fi

python -c "$probe_ollama" || {
  echo "Ollama did not start at $OLLAMA_HOST" >&2
  exit 1
}

ollama list | grep -F "nemotron-3-nano:30b" >/dev/null || {
  echo "Required Ollama model is missing: nemotron-3-nano:30b" >&2
  exit 1
}

python - <<'PY'
from pathlib import Path
import os
import fitz
import onko_loop
import biomedical_executor
from onko_loop.llm import OllamaLLM

paper = Path("/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop/inputs/papers/GWASMeta.pdf")
with fitz.open(paper) as document:
    if document.page_count < 1:
        raise SystemExit("GWASMeta.pdf has no readable pages")
    print(f"GWASMeta.pdf readable: {document.page_count} pages")
client = OllamaLLM({"models": {"local_general": "nemotron-3-nano:30b"}})
expected_host = f"http://{os.environ['OLLAMA_HOST']}"
if client.host != expected_host:
    raise SystemExit(f"Unexpected normalized Ollama host: {client.host}")
print(f"Generator Ollama host: {client.host}")
print("Python package imports: OK")
PY

python - <<'PY'
from biomedical_executor.coscientist.harmonizome import HarmonizomeStore
summary = HarmonizomeStore().summary()
if not summary.get("available") or int(summary.get("datasets", 0)) < 1 or int(summary.get("associations", 0)) < 1:
    raise SystemExit(f"Harmonizome index is unavailable or empty: {summary}")
print(f"Harmonizome index: {summary['datasets']} datasets; "
      f"{summary['associations']:,} gene-attribute associations")
PY

# Resolve the paper and warm the shared registry cache. This is the same automatic path used
# by the real paper+data job; it must produce paper-matched data, never a local RNA-seq fallback.
python "$ONKOLOOP/generator/scripts/resolve_paper_public_data.py" \
  --paper "$PAPER" --out-dir "$CHECK_DATA_DIR" --cache-dir "$PUBLIC_DATA_CACHE"
test -s "$CHECK_DATA_DIR/paper_public_data.tsv"
test -s "$CHECK_DATA_DIR/paper_data_resolution.json"

# Fast offline structural and synthetic execution checks.
bash "$ONKOLOOP/experiments/archive/04_test_figures.sh"
bash "$ONKOLOOP/experiments/archive/07_test_generator_contracts.sh"
python -m biomedical_executor.coscientist.test_capability_routing
python -m biomedical_executor.coscientist.test_gwas_analysis
python -m biomedical_executor.coscientist.test_harmonizome
python -m biomedical_executor.coscientist.test_scoring
python -m biomedical_executor.coscientist.grounded_score --selftest
python -m biomedical_executor.coscientist.test_verify
python -m onko_loop.test_ollama_host

# Live integration gates for both jobs that will be submitted next.
cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode paper
python -m biomedical_executor.coscientist.preflight --mode paper+data

echo "GWASMETA_CHECKS: PASS"
echo "The paper-only and paper+data jobs are ready to submit."
