#!/usr/bin/env bash
#SBATCH --job-name=cafcw_check
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/cafcw_check_%j.out
#SBATCH --error=/scratch/suranap/logs/cafcw_check_%j.err
set -euo pipefail

export ONKOLOOP=/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop
export PAPER="$ONKOLOOP/inputs/papers/GWASMeta.pdf"
export MODEL_TABLE="$ONKOLOOP/experiments/cafcw_2026/models.tsv"
export METHOD_TABLE="$ONKOLOOP/experiments/cafcw_2026/methods.tsv"
: "${BENCHMARK_ID:?submit with experiments/cafcw_2026/submit_all.sh}"
export BENCH_ROOT="$ONKOLOOP/outputs/cafcw2026/$BENCHMARK_ID"
export BENCH_DATA_DIR="$BENCH_ROOT/public_data"
export PUBLIC_DATA_CACHE="$ONKOLOOP/outputs/public_data/cache"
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
export MPLCONFIGDIR="/tmp/cafcw_check_${SLURM_JOB_ID:-manual}"
mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR"
echo "SLURM isolation: job=${SLURM_JOB_ID:-manual} restart=${SLURM_RESTART_COUNT:-0} ollama=$OLLAMA_HOST"

eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"

for path in "$PAPER" "$MODEL_TABLE" "$METHOD_TABLE" \
  "$ONKOLOOP/generator/configs/cafcw_five_model.json"; do
  test -s "$path" || { echo "Missing or empty: $path" >&2; exit 1; }
done
MODEL_COUNT="$(awk 'NF {n++} END {print n+0}' "$MODEL_TABLE")"
METHOD_COUNT="$(awk 'NF {n++} END {print n+0}' "$METHOD_TABLE")"
test "$MODEL_COUNT" -eq 5 || {
  echo "Expected 5 benchmark models, found $MODEL_COUNT" >&2
  exit 1
}
test "$METHOD_COUNT" -eq 3 || {
  echo "Expected 3 benchmark methods, found $METHOD_COUNT" >&2
  exit 1
}
for path in "$BIOEXEC_KG" "$BIOEXEC_KG_EXEC" "$BIOEXEC_LAKE" "$BIOEXEC_HARMONIZOME"; do
  test -d "$path" || { echo "Missing directory: $path" >&2; exit 1; }
done
test -s "$BIOEXEC_HARMONIZOME/harmonizome.sqlite" || {
  echo "Harmonizome index missing; run experiments/setup.sh first" >&2
  exit 1
}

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

probe='import os,sys,urllib.request
try: sys.exit(0 if urllib.request.urlopen("http://" + os.environ["OLLAMA_HOST"] + "/api/tags",timeout=3).status==200 else 1)
except Exception: sys.exit(1)'
if ! python -c "$probe"; then
  ollama serve >"/tmp/cafcw_check_ollama_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 45); do sleep 1; python -c "$probe" && break; done
fi
python -c "$probe" || { echo "Ollama did not start at $OLLAMA_HOST" >&2; exit 1; }

available="$(ollama list | awk 'NR>1 {print $1}')"
while IFS=$'\t' read -r registry_key model_tag label axis; do
  grep -Fx "$model_tag" <<<"$available" >/dev/null || {
    echo "Missing benchmark model: $model_tag ($label)" >&2
    exit 1
  }
  grep -F "${registry_key}:" "$ONKOLOOP/pipeline/models.yaml" >/dev/null || {
    echo "Model registry key missing: $registry_key" >&2
    exit 1
  }
  echo "MODEL OK: $label | $model_tag | $axis"
done < "$MODEL_TABLE"
while IFS=$'\t' read -r method_key method_label method_description; do
  case "$method_key" in validated|hybrid|agentic) ;; *) echo "Invalid method: $method_key" >&2; exit 1;; esac
  test -n "$method_label" -a -n "$method_description"
  echo "METHOD OK: $method_label | $method_key"
done < "$METHOD_TABLE"
echo "DESIGN OK: $MODEL_COUNT models x $METHOD_COUNT methods x 3 repeats x 2 modes = 90 runs"
for support_model in nemotron-cascade-2:latest nemotron-3-nano:4b nomic-embed-text:latest; do
  grep -Fx "$support_model" <<<"$available" >/dev/null || {
    echo "Missing fixed support model: $support_model" >&2
    exit 1
  }
done

python -m onko_loop.test_ollama_host
python "$ONKOLOOP/generator/scripts/resolve_paper_public_data.py" \
  --paper "$PAPER" --out-dir "$BENCH_DATA_DIR" --cache-dir "$PUBLIC_DATA_CACHE"
test -s "$BENCH_DATA_DIR/paper_public_data.tsv"
test -s "$BENCH_DATA_DIR/paper_data_resolution.json"
bash "$ONKOLOOP/experiments/archive/04_test_figures.sh"
bash "$ONKOLOOP/experiments/archive/07_test_generator_contracts.sh"
python -m onko_loop.test_analysis_contract
python -m biomedical_executor.coscientist.test_capability_routing
python -m biomedical_executor.coscientist.test_gwas_analysis
python -m biomedical_executor.coscientist.test_run_validate
python -m biomedical_executor.coscientist.test_onko_report
cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode paper
python -m biomedical_executor.coscientist.preflight --mode paper+data
echo "CAFCW2026_CHECKS: PASS"
