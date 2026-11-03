#!/usr/bin/env bash
# Shared compute-node entry point for Polaris PBS and UChicago Randi SLURM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/paths.sh"
: "${PAPER:?Set PAPER to a local PDF or text paper}"
: "${MODEL_KEY:?Set MODEL_KEY to a local Ollama key from pipeline/models.yaml}"
: "${OLLAMA_MODEL_TAG:?Set OLLAMA_MODEL_TAG to the matching Ollama tag}"
test -s "$PAPER" || { echo "Paper is missing or empty: $PAPER" >&2; exit 1; }
if [[ -n "${SUPP:-}" ]]; then
  test -s "$SUPP" || { echo "Supplement is missing or empty: $SUPP" >&2; exit 1; }
fi

PYTHON="$ONKOLOOP_ENV_PREFIX/bin/python"
OLLAMA="$ONKO_OLLAMA_ROOT/bin/ollama"
test -x "$PYTHON" && test -x "$OLLAMA" || {
  echo "Software setup is incomplete; run experiments/hpc/setup.sh" >&2
  exit 1
}
export PATH="$ONKO_OLLAMA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$ONKO_OLLAMA_ROOT/lib/ollama:${LD_LIBRARY_PATH:-}"
export OLLAMA_MODELS
JOB_ID="${SLURM_JOB_ID:-${PBS_JOBID:-}}"
JOB_ID="${JOB_ID%%.*}"
if [[ ! "$JOB_ID" =~ ^[0-9]+$ ]]; then JOB_ID="$$"; fi
export OLLAMA_HOST="127.0.0.1:$((20000 + JOB_ID % 20000))"
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export EXECUTOR_LLM_BACKEND=ollama
export EXECUTOR_LLM="$MODEL_KEY"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}"
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
export BIOEXEC_KG BIOEXEC_KG_EXEC BIOEXEC_HARMONIZOME

test -s "$BIOEXEC_KG/nodes.parquet" || { echo "OptimusKG requirements subset is not ready" >&2; exit 1; }
test -s "$BIOEXEC_KG/edges.parquet" || { echo "OptimusKG requirements edges subset is not ready" >&2; exit 1; }
test -s "$BIOEXEC_KG_EXEC/nodes.parquet" || { echo "OptimusKG executor subset is not ready" >&2; exit 1; }
test ! -e "$BIOEXEC_KG_EXEC/edges.parquet" || { echo "Executor subset must not contain edges.parquet" >&2; exit 1; }
"$PYTHON" -c 'import fitz, onko_loop, biomedical_executor' || {
  echo "OnKoLoop Python imports failed in the allocated job environment" >&2
  exit 1
}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

OLLAMA_PID=""
cleanup() {
  rc=$?
  if [[ -n "$OLLAMA_PID" ]] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT

probe='import os,sys,urllib.request
try: sys.exit(0 if urllib.request.urlopen("http://" + os.environ["OLLAMA_HOST"] + "/api/tags",timeout=3).status==200 else 1)
except Exception: sys.exit(1)'
if ! "$PYTHON" -c "$probe"; then
  "$OLLAMA" serve >"${TMPDIR:-/tmp}/onkoloop_ollama_${SLURM_JOB_ID:-${PBS_JOBID:-manual}}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 60); do sleep 1; "$PYTHON" -c "$probe" && break; done
fi
"$PYTHON" -c "$probe" || { echo "Ollama did not start at $OLLAMA_HOST" >&2; exit 1; }
"$OLLAMA" list | awk 'NR>1 {print $1}' | grep -qxF "$OLLAMA_MODEL_TAG" || {
  echo "Ollama model not staged: $OLLAMA_MODEL_TAG. Re-run setup.sh with this model in ONKO_OLLAMA_MODEL_TAGS." >&2
  exit 1
}

cd "$ONKOLOOP/pipeline"
"$PYTHON" -m biomedical_executor.coscientist.preflight --mode paper
RUN_MODE=paper
OUT_DIR="${OUT_DIR:-$ONKO_HPC_ROOT/outputs}"
STAMP="${STAMP:-${ONKO_HPC_SITE}_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-${PBS_JOBID:-manual}}}"
GENERATOR_CONFIG="$OUT_DIR/paper/run_$STAMP/hpc_generator_config.json"
mkdir -p "$(dirname "$GENERATOR_CONFIG")"
"$PYTHON" - "$ONKOLOOP/generator/configs/polaris_local_sweep.json" \
  "$GENERATOR_CONFIG" "$OLLAMA_MODEL_TAG" "$MODEL_KEY" <<'PY'
import json
import sys
from pathlib import Path

source, target, model_tag, model_key = sys.argv[1:]
config = json.loads(Path(source).read_text())
config.pop("_comment", None)
config["project_name"] = f"onkoloop_hpc_{model_key}"
for role in ("local_general", "local_reasoning", "local_bio", "local_fast"):
    config["models"][role] = model_tag
Path(target).write_text(json.dumps(config, indent=2) + "\n")
PY
CMD=("$PYTHON" -m biomedical_executor.coscientist.cli
  --mode paper --backend ollama --model "$MODEL_KEY"
  --generator-config "$GENERATOR_CONFIG"
  --model-profile local_open_weight --top-k "${TOP_K:-2}"
  --stamp "$STAMP" --out-dir "$OUT_DIR" --paper "$PAPER"
)
if [[ -n "${SUPP:-}" ]]; then CMD+=(--paper "$SUPP"); fi
CMD+=(--prompt "${PAPER_PROMPT:-Generate cancer-focused, paper-grounded hypotheses. Separate source evidence from speculation, and do not claim that a model score validates biological truth.}")
"${CMD[@]}"

HYPOTHESES="$OUT_DIR/$RUN_MODE/run_$STAMP/generator/hypotheses.json"
test -s "$HYPOTHESES" || {
  echo "Run completed without a non-empty hypotheses.json under $OUT_DIR/$RUN_MODE" >&2
  exit 1
}
echo "ONKOLOOP_PAPER_RUN: PASS | hypotheses=$HYPOTHESES"
