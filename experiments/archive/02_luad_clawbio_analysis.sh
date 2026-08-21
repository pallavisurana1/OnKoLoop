#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_luad
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_luad_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_luad_%j.err
#
# One-command TCGA-LUAD bulk RNA-seq analysis and figure workflow using ClawBio + local Ollama.
#
# What this job does:
#   1. activates the existing hypoLoop_gpu environment;
#   2. provisions ClawBio's selected RNA-seq DE skill;
#   3. checks the figure renderer with synthetic artifacts (no biological claim);
#   4. asks OnKoLoop to plan the supplied question and runs the selected local DE skill;
#   5. verifies the saved analysis is a PyDESeq2-backed result, not a fallback;
#   6. creates a publication-ready analysis figure and metrics comparison plot.
#
# Run from this directory:
#   sbatch 02_luad_clawbio_analysis.sh
# Follow progress:
#   tail -f /scratch/suranap/logs/onkoloop_luad_<JOB_ID>.out

set -euo pipefail

# ---- User-editable locations -------------------------------------------------
export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export XENA="${XENA:-/scratch/suranap/data/XENA/LUAD_gene_counts/TCGA-LUAD.star_counts.tsv}"
# One shared run root for paper and data experiments.  Modes create their own timestamped
# subdirectories below it (e.g. data+prompt/run_*); figures live beside all runs, not inside one.
export OUTPUT_ROOT="${OUTPUT_ROOT:-$ONKOLOOP/outputs/runs}"
export OUT_BASE="${OUT_BASE:-$OUTPUT_ROOT}"
export FIGURE_OUT_DIR="${FIGURE_OUT_DIR:-$OUTPUT_ROOT/figures/luad_local_de}"
# Optional: set PAPER_HYPOTHESES=/path/to/hypotheses.json to also render Figure 1.
export PAPER_HYPOTHESES="${PAPER_HYPOTHESES:-}"

mkdir -p /scratch/suranap/logs "$OUT_BASE" "$FIGURE_OUT_DIR"

# ---- Environment and local Ollama -------------------------------------------
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"
export PATH=/scratch/suranap/ollama_bin/bin:$PATH
export OLLAMA_MODELS=/scratch/suranap/ollama/models
# models.yaml constructs http://${OLLAMA_HOST}/v1, so this must be host:port only.
OLLAMA_PORT_SEED="${SLURM_JOB_ID:-$$}"
export OLLAMA_PORT="${OLLAMA_PORT:-$((20000 + OLLAMA_PORT_SEED % 20000))}"
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export EXECUTOR_LLM_BACKEND=ollama
export EXECUTOR_LLM=nemotron-nano-30b-dgx
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_matplotlib_${SLURM_JOB_ID:-local}}"
mkdir -p "$MPLCONFIGDIR"
echo "SLURM isolation: job=${SLURM_JOB_ID:-local} restart=${SLURM_RESTART_COUNT:-0} ollama=$OLLAMA_HOST"

echo "== OnKoLoop local DE + figures =="
echo "host: $(hostname)"
echo "python: $(command -v python)"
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
    sys.exit(0 if urllib.request.urlopen("http://" + os.environ["OLLAMA_HOST"] + "/api/tags", timeout=3).status == 200 else 1)
except Exception:
    sys.exit(1)'
if ! python -c "$probe_ollama"; then
  ollama serve > "/tmp/ollama_${SLURM_JOB_ID:-local}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 30); do
    sleep 1
    python -c "$probe_ollama" && break
  done
fi
python -c "$probe_ollama" || { echo "Ollama did not start at $OLLAMA_HOST" >&2; exit 1; }
ollama list | grep -F 'nemotron-3-nano:30b' >/dev/null || {
  echo "Required Ollama model nemotron-3-nano:30b is unavailable" >&2; exit 1;
}

# ---- Reproducible local analysis requirements --------------------------------
cd "$ONKOLOOP"
export PYTHONPATH="$ONKOLOOP/pipeline:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_KG_EXEC=/scratch/suranap/hypoloop_data/kg_subsets/executor
export BIOEXEC_ANALYSIS_BACKEND="clawbio"
export BIOEXEC_RALPH_ROUNDS=2

# This installs only when the selected ClawBio skill is absent, then probes its contract.
bash "$ONKOLOOP/experiments/00_check_clawbio.sh" --install
# Confirm that the plotting code itself is sound before spending GPU time.
bash "$ONKOLOOP/experiments/archive/04_test_figures.sh"
[ -f "$XENA" ] || { echo "Input matrix not found: $XENA" >&2; exit 1; }

cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode data+prompt

# ---- Agent-planned analysis; deterministic local executor -------------------
python -m biomedical_executor.coscientist.cli \
  --mode data+prompt \
  --data "$XENA" \
  --data "${CLINICAL:-/scratch/suranap/data/XENA/LUAD_gene_counts/TCGA-LUAD.gdc_clinical_biospecimen.tsv}" \
  --prompt $'Analyze the supplied TCGA-LUAD STAR gene-count matrix from UCSC Xena and supplied matching GDC biospecimen metadata. Use these two files directly; do not download or substitute an expression cohort. Join samples using normalized TCGA barcodes and exact sample_type.\n\nCompare Primary Tumor versus Solid Tissue Normal. Validate orientation, lossless integer-count recovery from log2(count+1), barcode-join coverage, group sizes, and count/metadata dimensions. Execute the selected local ClawBio rnaseq-de skill with its PyDESeq2 backend. Return the skill’s QC, PCA, MA, volcano, full DE table, and reproducibility bundle. Then map result ENSG IDs through local OptimusKG and Biomni gene_info, and perform separate up/down pathway enrichment from verified local Biomni MSigDB resources. A separate follow-up agent must inspect only the completed artifact manifest and installed ClawBio skill catalog, recommend at most three next analyses, label any networked option, and never execute a follow-up without scientist confirmation. Do not use DepMap, cell-line data, unrelated cohorts, or exploratory fallback statistics as confirmatory evidence.' \
  --backend ollama \
  --model nemotron-nano-30b-dgx \
  --generator-config "$ONKOLOOP/generator/configs/luad_single_model.json" \
  --model-profile local_open_weight \
  --top-k 1 \
  --out-dir "$OUT_BASE"

# Pick the newly completed run. Names are timestamped, so lexical order is time order.
RUN_DIR="$(find "$OUT_BASE/data+prompt" -mindepth 1 -maxdepth 1 -type d -name 'run_*' -print | sort | tail -n 1)"
[ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ] || { echo "No completed run directory found" >&2; exit 1; }
echo "Completed run: $RUN_DIR"

# Do not create a confirmatory figure from a degraded fallback.
export RUN_DIR
python - <<'PY'
import json, os
from pathlib import Path
matches = list(Path(os.environ['RUN_DIR']).rglob('local_de_manifest.json'))
if not matches:
    raise SystemExit('Missing local_de_manifest.json')
payload = json.loads(matches[0].read_text())
method = (payload.get('manifest') or {}).get('method') or payload.get('method')
if method not in {'pydeseq2', 'clawbio_rnaseq_pydeseq2'}:
    raise SystemExit(f"Analysis did not complete with a PyDESeq2-backed method (method={method!r}); refusing confirmatory figure")
print(f"Verified confirmatory method: {method}")
PY

# ---- Evidence figure, machine-readable metrics, and comparison panel ---------
python "$ONKOLOOP/generator/scripts/make_paper_figures.py" analysis \
  --run-dir "$RUN_DIR" --out-dir "$FIGURE_OUT_DIR"
python "$ONKOLOOP/generator/scripts/plot_run_comparison.py" \
  "$RUN_DIR" --out-dir "$FIGURE_OUT_DIR/run_comparison"

if [ -n "$PAPER_HYPOTHESES" ]; then
  [ -f "$PAPER_HYPOTHESES" ] || { echo "PAPER_HYPOTHESES not found: $PAPER_HYPOTHESES" >&2; exit 1; }
  python "$ONKOLOOP/generator/scripts/make_paper_figures.py" hypotheses \
    --input "$PAPER_HYPOTHESES" --out-dir "$FIGURE_OUT_DIR"
fi

echo "== SUCCESS =="
echo "Run artifacts:    $RUN_DIR"
echo "Paper figures:    $FIGURE_OUT_DIR"
find "$FIGURE_OUT_DIR" -maxdepth 2 -type f \( -name '*.png' -o -name '*.pdf' -o -name '*.json' -o -name '*.csv' \) -print
