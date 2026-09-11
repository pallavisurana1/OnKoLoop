#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_gwasmeta_public
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_gwasmeta_public_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_gwasmeta_public_%j.err

# Paper+data experiment for GWASMeta.pdf using paper-matched public GWAS association data.
# It deliberately does not use LUAD, RNA-seq differential expression, or ClawBio.
set -euo pipefail
export ONKOLOOP="${ONKOLOOP:-/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop}"
export PAPER="${PAPER:-$ONKOLOOP/inputs/papers/GWASMeta.pdf}"
# Optional companion supplementary PDF. --paper is action="append" in cli.py, so passing
# it as a second --paper flag folds its text into the same hybrid retrieval index and
# source-claim ledger as the main manuscript, without changing DOI/PMID resolution (which
# still reads only $PAPER).
export SUPP="${SUPP:-}"
export OUTPUT_ROOT="$ONKOLOOP/outputs/runs"
export PUBLIC_DATA_ROOT="$ONKOLOOP/outputs/public_data/gwasmeta"
export PUBLIC_DATA_CACHE="$ONKOLOOP/outputs/public_data/cache"
export FIGURE_ROOT="$OUTPUT_ROOT/figures/gwasmeta_public_data"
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
export BIOEXEC_RALPH_ROUNDS=2
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/onkoloop_gwasmeta_public_${SLURM_JOB_ID:-manual}"
RUN_STAMP="$(date +%y%m%d_%H%M%S)_${SLURM_JOB_ID:-manual}"
RUN_DIR="$OUTPUT_ROOT/paper+data/run_$RUN_STAMP"
DATA_DIR="$PUBLIC_DATA_ROOT/run_$RUN_STAMP"
FIGURE_DIR="$FIGURE_ROOT/run_$RUN_STAMP"
mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR" "$DATA_DIR" "$FIGURE_DIR"
echo "SLURM isolation: job=${SLURM_JOB_ID:-manual} restart=${SLURM_RESTART_COUNT:-0} ollama=$OLLAMA_HOST"

eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"
test -s "$PAPER" || { echo "Paper missing: $PAPER" >&2; exit 1; }
if [ -n "$SUPP" ]; then
  test -s "$SUPP" || { echo "Supplementary PDF missing: $SUPP" >&2; exit 1; }
fi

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
  ollama serve >"/tmp/ollama_gwasmeta_public_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 45); do sleep 1; python -c "$probe" && break; done
fi
python -c "$probe" || { echo "Ollama did not start at $OLLAMA_HOST" >&2; exit 1; }
ollama list | grep -F "nemotron-3-nano:30b" >/dev/null || { echo "Missing nemotron-3-nano:30b" >&2; exit 1; }

# Resolve paper identity and acquire a compatible official dataset automatically. The bulk
# registry release is cached across papers/sessions; only the small paper-specific table is new.
python "$ONKOLOOP/generator/scripts/resolve_paper_public_data.py" \
  --paper "$PAPER" --out-dir "$DATA_DIR" --cache-dir "$PUBLIC_DATA_CACHE"
PUBLIC_DATA="$DATA_DIR/paper_public_data.tsv"
PROVENANCE="$DATA_DIR/paper_public_data_provenance.json"
RESOLUTION="$DATA_DIR/paper_data_resolution.json"
test -s "$PUBLIC_DATA"; test -s "$PROVENANCE"; test -s "$RESOLUTION"

cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode paper+data
PAPER_ARGS=(--paper "$PAPER")
if [ -n "$SUPP" ]; then
  PAPER_ARGS+=(--paper "$SUPP")
fi
python -m biomedical_executor.coscientist.cli \
  --mode paper+data "${PAPER_ARGS[@]}" --data "$PUBLIC_DATA" \
  --prompt $'Analyze the supplied paper together with the automatically resolved NHGRI-EBI GWAS Catalog table. Use the relation column: source_publication rows are recuration of this paper, while comparable_publication rows come from exact phenotype-matched other publications and are external comparison, not automatically independent replication. This is a GWAS association experiment, not RNA-seq: do not invoke ClawBio rnaseq-de, PyDESeq2, TCGA-LUAD, or tumor-versus-normal differential expression. Verify loci, effect estimates and P values and explicitly assess whether lead loci recur across other publications. The Provider may retrieve only scientifically compatible open association, locus-annotation, aggregate eQTL or regulatory resources identified from the paper. Never substitute unrelated phenotypes or cohorts. Do not claim genotype-expression association or individual-level validation when controlled data are unavailable. Mark such tests inconclusive or not testable and record every external source and access date.' \
  --backend ollama --model nemotron-nano-30b-dgx \
  --generator-config "$ONKOLOOP/generator/configs/gwasmeta_single_model.json" \
  --model-profile local_open_weight --top-k "${TOP_K:-4}" \
  --stamp "$RUN_STAMP" --out-dir "$OUTPUT_ROOT"

test -s "$RUN_DIR/report.md"; test -s "$RUN_DIR/report.pdf"
HYPOTHESES_JSON="$RUN_DIR/generator/hypotheses.json"
test -s "$HYPOTHESES_JSON"
python "$ONKOLOOP/generator/scripts/make_paper_figures.py" hypotheses --input "$HYPOTHESES_JSON" --out-dir "$FIGURE_DIR"
python "$ONKOLOOP/generator/scripts/make_gwasmeta_public_figure.py" --input "$PUBLIC_DATA" --out-dir "$FIGURE_DIR"
cp "$PROVENANCE" "$RUN_DIR/gwasmeta_public_data_provenance.json"
cp "$RESOLUTION" "$RUN_DIR/paper_data_resolution.json"
echo "GWASMETA_PUBLIC_PAPER_DATA: SUCCESS"
echo "Run: $RUN_DIR"
echo "Report: $RUN_DIR/report.pdf"
echo "Retrieved data: $PUBLIC_DATA"
echo "Figure 1: $FIGURE_DIR/figure1_hypothesis_generation.png"
echo "Figure 2: $FIGURE_DIR/figure2_gwas_public_associations.png"
