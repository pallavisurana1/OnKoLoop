#!/usr/bin/env bash
#SBATCH --job-name=onko_check
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onko_check_%j.out
#SBATCH --error=/scratch/suranap/logs/onko_check_%j.err
# STEP 0 — preflight for every step (models, data, tests); also verifies the staged pairs and stages the shared GWAS Catalog table.
set -euo pipefail
source "${ONKOLOOP:-${SLURM_SUBMIT_DIR:-$PWD}}/steps/common.sh"
: "${BENCHMARK_ID:?submit with steps/submit_all.sh}"
export BENCH_ROOT="$OUT_BASE/$BENCHMARK_ID"
mkdir -p /scratch/suranap/logs "$BENCH_ROOT/step0_setup"
export MPLCONFIGDIR="/tmp/onko_check_${SLURM_JOB_ID:-manual}"; mkdir -p "$MPLCONFIGDIR"
export OLLAMA_PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 20000))); export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export EXECUTOR_LLM_BACKEND=ollama EXECUTOR_LLM=nemotron-nano-30b-dgx BIOEXEC_ANALYSIS_BACKEND=generic
activate_env

for p in "$GWAS_PAPER" "$MODEL_TABLE" "$METHOD_TABLE" "$GEN_CONFIG_SRC"; do
  test -s "$p" || { echo "Missing or empty: $p" >&2; exit 1; }
done
test "$(count_rows "$MODEL_TABLE")" -eq 5 || { echo "Expected 5 benchmark models in $MODEL_TABLE" >&2; exit 1; }
TABLES="$MODEL_TABLE"; if [ "$INCLUDE_LARGE" = 1 ] && [ -s "$MODEL_TABLE_LARGE" ]; then TABLES="$MODEL_TABLE $MODEL_TABLE_LARGE"; fi
test "$(count_rows "$METHOD_TABLE")" -ge 1
for d in "$BIOEXEC_KG" "$BIOEXEC_KG_EXEC" "$BIOEXEC_LAKE" "$BIOEXEC_HARMONIZOME"; do
  test -d "$d" || { echo "Missing directory: $d" >&2; exit 1; }
done
test -s "$BIOEXEC_HARMONIZOME/harmonizome.sqlite" || { echo "Run experiments/setup.sh first" >&2; exit 1; }

# Experiment 1 inputs were staged (copied) by submit_all.sh; verify only.
test -s "$PAIRS_STAGE/pairs.tsv" -a -s "$PAIRS_STAGE/pairs_key.tsv" || { echo "run submit_all.sh (stages $PAIRS_STAGE)" >&2; exit 1; }
test "$(find "$PAIRS_STAGE" -maxdepth 1 -name '*.pdf' | wc -l)" -eq $((2 * EXPECT_PAIRS)) || { echo "staged PDF count wrong" >&2; exit 1; }

OLLAMA_PID=""; trap '[ -n "$OLLAMA_PID" ] && kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
probe='import os,sys,urllib.request
try: sys.exit(0 if urllib.request.urlopen("http://"+os.environ["OLLAMA_HOST"]+"/api/tags",timeout=3).status==200 else 1)
except Exception: sys.exit(1)'
if ! python -c "$probe"; then
  ollama serve >"/tmp/onko_check_ollama_${SLURM_JOB_ID:-manual}.log" 2>&1 & OLLAMA_PID=$!
  for _ in $(seq 1 45); do sleep 1; python -c "$probe" && break; done
fi
python -c "$probe" || { echo "Ollama did not start" >&2; exit 1; }
available="$(ollama list | awk 'NR>1 {print $1}')"
for TABLE in $TABLES; do
  while IFS=$'\t' read -r key tag label axis; do
    case "$key" in ""|\#*) continue;; esac
    grep -Fx "$tag" <<<"$available" >/dev/null || { echo "Missing model: $tag (ollama pull it; table $TABLE)" >&2; exit 1; }
    grep -F "${key}:" "$ONKOLOOP/pipeline/models.yaml" >/dev/null || { echo "Registry key missing: $key" >&2; exit 1; }
    echo "MODEL OK: $label | $tag | $axis"
  done < "$TABLE"
done
while IFS=$'\t' read -r mk ml md; do
  case "$mk" in ""|\#*) continue;; validated|hybrid|agentic) echo "METHOD OK: $ml";; *) echo "Invalid method $mk" >&2; exit 1;; esac
done < "$METHOD_TABLE"
for m in nemotron-cascade-2:latest nemotron-3-nano:4b nomic-embed-text:latest; do
  grep -Fx "$m" <<<"$available" >/dev/null || { echo "Missing support model: $m" >&2; exit 1; }
done

# Experiment 2 input: one fixed, checksummed GWAS Catalog table shared by every paper+data cell.
python "$ONKOLOOP/generator/scripts/resolve_paper_public_data.py" \
  --paper "$GWAS_PAPER" --out-dir "$BENCH_ROOT/step0_setup/public_data" --cache-dir "$ONKOLOOP/outputs/public_data/cache"
test -s "$BENCH_ROOT/step0_setup/public_data/paper_public_data.tsv"

python -m onko_loop.test_ollama_host
python -m onko_loop.test_analysis_contract
python -m biomedical_executor.coscientist.test_capability_routing
python -m biomedical_executor.coscientist.test_gwas_analysis
python -m biomedical_executor.coscientist.test_run_validate
python -m biomedical_executor.coscientist.test_onko_report
python "$STEPS/step6_figures/make_manuscript_figures.py" --self-test
python "$STEPS/step4_plain_llm_baseline/plain_llm_baseline.py" --self-test
python "$STEPS/step5_public_benchmarks/scifact_eval.py" --self-test
cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode paper
python -m biomedical_executor.coscientist.preflight --mode paper+data \
  || { [ "${ALLOW_DEGRADED:-0}" = 1 ] && echo "WARNING: paper+data preflight degraded; continuing because ALLOW_DEGRADED=1 (do NOT use for study results)"; }
echo "ONKOLOOP2026_CHECKS: PASS"
