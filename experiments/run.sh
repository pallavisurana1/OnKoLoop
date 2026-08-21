#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_run
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_run_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_run_%j.err
# THE run script — fully self-contained: offline test board, then the real paper+data run
# (Ollama spin-up, public-data resolution, executor loop, report, figures). Works via
# sbatch or plain `bash experiments/run.sh` on a GPU node.
#
# PAPER + SUPP auto-detected from $BUNDLE (supplement = filename containing "supp"),
# or set PAPER=/path.pdf [SUPP=/path.pdf]. SKIP_TESTS=0 to run the offline board first.
#
# ── reference commands ────────────────────────────────────────────────────────────────
# Interactive node instead of sbatch:
#   srun --job-name=onkoloop --partition=gpuq --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=06:00:00 --pty bash
#   cd $ONKOLOOP && bash experiments/run.sh
#
# Multiple models — one job per executor/judge model (EXECUTOR_LLM = registry key):
#   for M in nemotron-nano-30b-dgx qwen3-14b-dgx nemotron-nano-4b-dgx; do
#     sbatch --export=ALL,JAVA_MODULE=openjdk,EXECUTOR_LLM=$M experiments/run.sh
#   done
#   Note: EXECUTOR_LLM switches the executor/judge; the GENERATOR model lives in
#   --generator-config (generator/configs/gwasmeta_single_model.json) — pass a different
#   config json to sweep the generator too.
# Per-role mix (planner/coder/synthesizer on different small models):
#   sbatch --export=ALL,BIOEXEC_PLANNER_MODEL=nemotron-nano-4b-dgx,BIOEXEC_CODER_MODEL=qwen3-14b-dgx experiments/run.sh
set -euo pipefail

export ONKOLOOP="${ONKOLOOP:-/scratch/suranap/git_dir/OnKoLoop_Aug20/OnKoLoop}"
[ -d "$ONKOLOOP" ] || export ONKOLOOP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export BUNDLE="${BUNDLE:-/scratch/suranap/OnKoLoop_generated_files/gwasmeta_bundle}"

# ── environment ───────────────────────────────────────────────────────────────────────
java -version 2>&1 | grep -qE 'version "(1[7-9]|[2-9][0-9])' \
  || module load "${JAVA_MODULE:-openjdk}" 2>/dev/null || true
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"
export PATH="/scratch/suranap/ollama_bin/bin:$PATH"
export OLLAMA_MODELS=/scratch/suranap/ollama/models
export OLLAMA_PORT="${OLLAMA_PORT:-$((20000 + ${SLURM_JOB_ID:-$$} % 20000))}"
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export EXECUTOR_LLM_BACKEND=ollama
export EXECUTOR_LLM="${EXECUTOR_LLM:-nemotron-nano-30b-dgx}"
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_KG_EXEC=/scratch/suranap/hypoloop_data/kg_subsets/executor
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
# Installed nf-core pipelines (any of them runnable via coscientist.nf_pipelines)
PIPELINES_ENV="${PIPELINES_DIR:-/scratch/suranap/hypoloop_data/nextflow_pipelines}/pipelines.env"
[ -f "$PIPELINES_ENV" ] && source "$PIPELINES_ENV"
export BIOEXEC_ANALYSIS_BACKEND="${BIOEXEC_ANALYSIS_BACKEND:-generic}"
export BIOEXEC_RALPH_ROUNDS="${BIOEXEC_RALPH_ROUNDS:-2}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/onkoloop_run_${SLURM_JOB_ID:-manual}"
RUN_STAMP="$(date +%y%m%d_%H%M%S)_${SLURM_JOB_ID:-manual}"
OUTPUT_ROOT="$ONKOLOOP/outputs/runs"
RUN_DIR="$OUTPUT_ROOT/paper+data/run_$RUN_STAMP"
DATA_DIR="$ONKOLOOP/outputs/public_data/gwasmeta/run_$RUN_STAMP"
FIGURE_DIR="$OUTPUT_ROOT/figures/gwasmeta_public_data/run_$RUN_STAMP"
mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR" "$DATA_DIR" "$FIGURE_DIR"

# ── papers: main + supplementary from the bundle ─────────────────────────────────────
if [ -z "${PAPER:-}" ]; then
  export SUPP="$(find "$BUNDLE" -maxdepth 1 -iname '*supp*.pdf' -print -quit)"
  export PAPER="$(find "$BUNDLE" -maxdepth 1 -iname '*.pdf' ! -iname '*supp*' -print -quit)"
  [ -n "$PAPER" ] || { echo "no PDF found in $BUNDLE — pass PAPER=/path.pdf" >&2; exit 1; }
fi
test -s "$PAPER" || { echo "paper missing: $PAPER" >&2; exit 1; }
echo "paper: $PAPER"
echo "supp : ${SUPP:-(none)}"

# ── stage 1: offline test board — prove the wiring for $0 before touching the GPU ────
SKIP_TESTS="${SKIP_TESTS:-1}"   # board already green on this checkout; SKIP_TESTS=0 re-runs it
if [ "$SKIP_TESTS" != "1" ]; then
  echo; echo "== stage 1/2: offline test board (SKIP_TESTS=1 to skip) =="
  (
    export BIOEXEC_OFFLINE=1 EXECUTOR_LLM_BACKEND=stub
    SKIP="biomedical_executor.coscientist.test_discovery ${ONKOLOOP_TEST_SKIP:-}"
    python3 -c "import academy" 2>/dev/null || SKIP="$SKIP biomedical_executor.loop.test_retry \
      biomedical_executor.loop.test_runner_e2e biomedical_executor.coscientist.test_acquisition \
      biomedical_executor.coscientist.test_demo_pipeline biomedical_executor.coscientist.test_five_agent"
    pass=0; fail=0; failed=""
    for m in $( (cd "$ONKOLOOP/pipeline" && find biomedical_executor -name 'test_*.py';
                 cd "$ONKOLOOP/generator" && find onko_loop -name 'test_*.py') \
                | sed 's|/|.|g; s|\.py$||' | sort); do
      case " $SKIP " in *" $m "*) continue;; esac
      if python3 -m "$m" >/dev/null 2>&1; then pass=$((pass+1));
      else fail=$((fail+1)); failed="$failed $m"; fi
    done
    echo "test board: $pass passed, $fail failed${failed:+ —$failed}"
    [ "$fail" -eq 0 ]
  ) || { echo "offline board FAILED — stopping before GPU work (rerun failing suites by name)" >&2; exit 1; }
fi

# ── stage 2: Ollama up ────────────────────────────────────────────────────────────────
echo; echo "== stage 2/2: paper+data on $EXECUTOR_LLM (ollama=$OLLAMA_HOST) =="
OLLAMA_PID=""
cleanup() { [ -n "$OLLAMA_PID" ] && kill "$OLLAMA_PID" 2>/dev/null && wait "$OLLAMA_PID" 2>/dev/null || true; }
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
probe='import os,sys,urllib.request
try: sys.exit(0 if urllib.request.urlopen("http://"+os.environ["OLLAMA_HOST"]+"/api/tags",timeout=3).status==200 else 1)
except Exception: sys.exit(1)'
if ! python -c "$probe"; then
  ollama serve >"/tmp/ollama_run_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 45); do sleep 1; python -c "$probe" && break; done
fi
python -c "$probe" || { echo "Ollama did not start at $OLLAMA_HOST" >&2; exit 1; }

# ── resolve paper-matched public GWAS data (registry release cached across runs) ─────
python "$ONKOLOOP/generator/scripts/resolve_paper_public_data.py" \
  --paper "$PAPER" --out-dir "$DATA_DIR" --cache-dir "$ONKOLOOP/outputs/public_data/cache"
PUBLIC_DATA="$DATA_DIR/paper_public_data.tsv"
test -s "$PUBLIC_DATA"

# ── the real run ──────────────────────────────────────────────────────────────────────
cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode paper+data
PAPER_ARGS=(--paper "$PAPER"); [ -n "${SUPP:-}" ] && PAPER_ARGS+=(--paper "$SUPP")
python -m biomedical_executor.coscientist.cli \
  --mode paper+data "${PAPER_ARGS[@]}" --data "$PUBLIC_DATA" \
  --prompt $'Analyze the supplied paper together with the automatically resolved NHGRI-EBI GWAS Catalog table. Use the relation column: source_publication rows are recuration of this paper, while comparable_publication rows come from exact phenotype-matched other publications and are external comparison, not automatically independent replication. This is a GWAS association experiment, not RNA-seq: do not invoke ClawBio rnaseq-de, PyDESeq2, TCGA-LUAD, or tumor-versus-normal differential expression. Verify loci, effect estimates and P values and explicitly assess whether lead loci recur across other publications. The Provider may retrieve only scientifically compatible open association, locus-annotation, aggregate eQTL or regulatory resources identified from the paper. Never substitute unrelated phenotypes or cohorts. Do not claim genotype-expression association or individual-level validation when controlled data are unavailable. Mark such tests inconclusive or not testable and record every external source and access date.' \
  --backend ollama --model "$EXECUTOR_LLM" \
  --generator-config "$ONKOLOOP/generator/configs/gwasmeta_single_model.json" \
  --model-profile local_open_weight --top-k "${TOP_K:-4}" \
  --stamp "$RUN_STAMP" --out-dir "$OUTPUT_ROOT"

# ── artifacts + figures ───────────────────────────────────────────────────────────────
test -s "$RUN_DIR/report.md"; test -s "$RUN_DIR/report.pdf"
HYPOTHESES_JSON="$RUN_DIR/generator/hypotheses.json"; test -s "$HYPOTHESES_JSON"
python "$ONKOLOOP/generator/scripts/make_paper_figures.py" hypotheses --input "$HYPOTHESES_JSON" --out-dir "$FIGURE_DIR"
python "$ONKOLOOP/generator/scripts/make_gwasmeta_public_figure.py" --input "$PUBLIC_DATA" --out-dir "$FIGURE_DIR"
cp "$DATA_DIR/paper_public_data_provenance.json" "$RUN_DIR/gwasmeta_public_data_provenance.json" 2>/dev/null || true
cp "$DATA_DIR/paper_data_resolution.json" "$RUN_DIR/paper_data_resolution.json" 2>/dev/null || true
echo "ONKOLOOP_RUN: SUCCESS"
echo "Run    : $RUN_DIR"
echo "Report : $RUN_DIR/report.pdf"
echo "Figures: $FIGURE_DIR"

## srun --job-name=onkoloop --partition=gpuq --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=06:00:00 --pty bash
