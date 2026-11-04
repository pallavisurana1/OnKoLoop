#!/usr/bin/env bash
# Shared environment + the one-cell runner used by steps 2, 3 and 4. Source, do not execute.
# Every step reads this so cluster paths, model tables and settings live in ONE place.
export ONKOLOOP="${ONKOLOOP:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$ONKOLOOP/config.local.sh" ] && source "$ONKOLOOP/config.local.sh"
export TOOLS="${TOOLS:-/scratch/suranap/onkoloop_tools}"
export PAIRS_SRC="${PAIRS_SRC:-$ONKOLOOP/manuscript/validation_pairs/source}"   # flawed.pdf + comparator.pdf per pair
export STEPS="$ONKOLOOP/steps"
export OUT_BASE="${OUT_BASE:-$ONKOLOOP/outputs/onkoloop2026}"   # one folder per BENCHMARK_ID
export MODEL_TABLE="${MODEL_TABLE:-$STEPS/models.tsv}"
export METHOD_TABLE="${METHOD_TABLE:-$STEPS/step3_gwasmeta/methods.tsv}"
export GEN_CONFIG_SRC="$ONKOLOOP/generator/configs/cafcw_five_model.json"
# ---- resource locations: first existing candidate wins; any variable can be overridden from the environment ----
# (onkoloop_tools/data/... is the current home; /scratch/suranap/hypoloop_data and the old ollama dirs are fallbacks)
pick() { local p; for p in "$@"; do [ -e "$p" ] && { echo "$p"; return; }; done; echo "$1"; }
DATA="$TOOLS/data"; OLDDATA=/scratch/suranap/hypoloop_data
export GWAS_PAPER="${GWAS_PAPER:-$(pick "$ONKOLOOP/manuscript/GWAS_meta/GWASMeta.pdf" "$ONKOLOOP/inputs/papers/GWASMeta.pdf")}"
# Python environment: your conda env first (override with CONDA_SH / ONKO_ENV); micromamba hypoLoop_gpu is the fallback.
export CONDA_SH="${CONDA_SH:-/gpfs/data/garassino-lab/DRP/personal/suranap/miniconda3/etc/profile.d/conda.sh}"
export ONKO_ENV="${ONKO_ENV:-$(pick "$TOOLS/envs/onkoloop" /ess/scratch/scratch1/suranap/onkoloop_tools/envs/onkoloop)}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$(pick "$TOOLS/micromamba" /scratch/suranap/micromamba)}"
OLLAMA_ROOT="$(pick "$TOOLS/ollama/bin" /scratch/suranap/ollama_bin/bin)"; export PATH="$OLLAMA_ROOT:$PATH"
[ -d "$TOOLS/ollama/lib/ollama" ] && export LD_LIBRARY_PATH="$TOOLS/ollama/lib/ollama${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$(pick "$TOOLS/ollama_models" /scratch/suranap/ollama/models)}"
export BIOEXEC_KG="${BIOEXEC_KG:-$(pick "$DATA/kg_subsets/requirements" "$OLDDATA/kg_subsets/requirements")}"
export BIOEXEC_KG_EXEC="${BIOEXEC_KG_EXEC:-$(pick "$DATA/kg_subsets/executor" "$OLDDATA/kg_subsets/executor")}"
export BIOEXEC_LAKE="${BIOEXEC_LAKE:-$(pick "$DATA/biomni_lake_staged" "$DATA/biomni_lake" "$OLDDATA/biomni_lake_staged")}"
export BIOEXEC_HARMONIZOME="${BIOEXEC_HARMONIZOME:-$(pick "$DATA/harmonizome" "$OLDDATA/harmonizome")}"
BIOMNI_DIR="${BIOMNI_DIR:-$(pick "$TOOLS/Biomni" "$TOOLS/repos/Biomni" "$DATA/Biomni" "$OLDDATA/Biomni")}"; export BIOMNI_DIR
export BIOEXEC_RALPH_ROUNDS="${BIOEXEC_RALPH_ROUNDS:-2}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator:$BIOMNI_DIR${PYTHONPATH:+:$PYTHONPATH}"
export REPEATS_GWAS="${REPEATS_GWAS:-3}"     # experiment 2 repeats per model x method x mode
export REPEATS_PAIRS="${REPEATS_PAIRS:-1}"   # experiment 1 repeats per model x paper
export PAIRS_STAGE="${PAIRS_STAGE:-$ONKOLOOP/manuscript/validation_pairs}"   # flawed/comparator PDFs + key
export MODEL_TABLE_LARGE="${MODEL_TABLE_LARGE:-$STEPS/models_large.tsv}"   # multi-GPU models
export INCLUDE_LARGE="${INCLUDE_LARGE:-1}"
export LARGE_GPUS="${LARGE_GPUS:-2}" LARGE_MEM="${LARGE_MEM:-160G}" LARGE_TIME="${LARGE_TIME:-16:00:00}" LARGE_CONC="${LARGE_CONC:-1}"
export ARGO_TABLE="${ARGO_TABLE:-$ONKOLOOP/experiments/argo2026/models.tsv}"   # frontier models (id, label)
export ARGO_REPEATS="${ARGO_REPEATS:-1}" ARGO_CONCURRENCY="${ARGO_CONCURRENCY:-2}"
export EXPECT_PAIRS="${EXPECT_PAIRS:-5}"
count_rows() { awk 'NF && $1 !~ /^#/ {n++} END {print n+0}' "$1"; }
export -f count_rows 2>/dev/null || true

activate_env() {
  set +u   # conda's activate scripts read unset variables
  if [ -f "$CONDA_SH" ] && [ -d "$ONKO_ENV" ]; then
    source "$CONDA_SH"; conda activate "$ONKO_ENV"
  else
    eval "$(micromamba shell hook --shell bash)"; micromamba activate hypoLoop_gpu
  fi
  set -u
  export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"
}

# write_status STATUS EXIT — dumps $STATUS_FIELDS (space-separated env var names) to $STATUS_FILE
write_status() {
  STATUS_VALUE="$1" EXIT_VALUE="$2" python - <<'PY'
import json, os
from datetime import datetime, timezone
from pathlib import Path
rec = {k.lower(): os.environ.get(k, "") for k in os.environ["STATUS_FIELDS"].split()}
rec["mode"] = rec.pop("bench_mode", "paper")
rec["repeat"] = int(rec.get("repeat") or 0)
rec.update(status=os.environ["STATUS_VALUE"], exit_code=int(os.environ["EXIT_VALUE"]),
           updated_utc=datetime.now(timezone.utc).isoformat())
Path(os.environ["STATUS_FILE"]).write_text(json.dumps(rec, indent=2) + "\n")
PY
}

# run_cell — one model x paper x method x repeat. Required env:
#   BENCH_MODE (paper|paper+data) MODEL_KEY MODEL_TAG METHOD_KEY PAPER PROMPT RUN_STAMP
#   TASK_OUT_ROOT RUN_DIR CONFIG_PATH STATUS_FILE STATUS_FIELDS ; optional PUBLIC_DATA FIGURE_DIR
run_cell() {
  local CURRENT_STATUS=running
  mkdir -p "$(dirname "$CONFIG_PATH")" "$(dirname "$STATUS_FILE")" "$TASK_OUT_ROOT" /scratch/suranap/logs
  export MPLCONFIGDIR="/tmp/onkoloop_${SLURM_ARRAY_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}"; mkdir -p "$MPLCONFIGDIR"
  export OLLAMA_PORT=$((20000 + (${SLURM_JOB_ID:-1} % 20000)))
  export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
  export BIOEXEC_METHOD_POLICY="$METHOD_KEY" EXECUTOR_LLM_BACKEND=ollama EXECUTOR_LLM="$MODEL_KEY" \
         BIOEXEC_ANALYSIS_BACKEND=generic
  echo "SLURM job=${SLURM_JOB_ID:-manual} ollama=$OLLAMA_HOST model=$MODEL_TAG method=$METHOD_KEY mode=$BENCH_MODE"
  echo "paper: $PAPER"
  OLLAMA_PID=""
  _cell_cleanup() { rc=$?; [ "$CURRENT_STATUS" = complete ] || write_status failed "$rc"
    [ -n "$OLLAMA_PID" ] && kill "$OLLAMA_PID" 2>/dev/null; exit "$rc"; }
  trap _cell_cleanup EXIT
  write_status running 0
  python - "$GEN_CONFIG_SRC" "$CONFIG_PATH" "$MODEL_TAG" <<'PY'
import json, sys
from pathlib import Path
source, target, swept = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
cfg = json.loads(source.read_text())
cfg["project_name"] = "onkoloop2026_" + swept.replace(":", "_").replace("/", "_")
cfg["models"].update(local_general=swept, local_bio=swept, local_reasoning="nemotron-cascade-2:latest")
target.write_text(json.dumps(cfg, indent=2) + "\n")   # local_fast stays nemotron-3-nano:4b for all cells
PY
  ollama serve >"/tmp/ollama_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 & OLLAMA_PID=$!
  local probe="import sys,urllib.request
try: sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:${OLLAMA_PORT}/api/tags',timeout=3).status==200 else 1)
except Exception: sys.exit(1)"
  for _ in $(seq 1 60); do sleep 1; python -c "$probe" && break; done
  python -c "$probe" || { echo "Ollama did not start on $OLLAMA_PORT" >&2; return 1; }
  ollama list | awk 'NR>1 {print $1}' | grep -Fx "$MODEL_TAG" >/dev/null

  cd "$ONKOLOOP/pipeline"
  local CMD=(python -m biomedical_executor.coscientist.cli --mode "$BENCH_MODE" --paper "$PAPER"
    --prompt "$PROMPT" --backend ollama --model "$MODEL_KEY" --generator-config "$CONFIG_PATH"
    --method-policy "$METHOD_KEY" --model-profile local_open_weight --top-k "${TOP_K:-2}"
    --stamp "$RUN_STAMP" --out-dir "$TASK_OUT_ROOT")
  [ "$BENCH_MODE" = "paper+data" ] && CMD+=(--data "$PUBLIC_DATA")
  "${CMD[@]}"
  for f in report.md report.pdf report_detailed.md report_detailed.pdf generator/hypotheses.json; do
    test -s "$RUN_DIR/$f" || { echo "missing output: $f" >&2; return 1; }
  done
  if [ -n "${FIGURE_DIR:-}" ]; then
    mkdir -p "$FIGURE_DIR"
    python "$ONKOLOOP/generator/scripts/make_paper_figures.py" hypotheses \
      --input "$RUN_DIR/generator/hypotheses.json" --out-dir "$FIGURE_DIR" || true
  fi
  CURRENT_STATUS=complete
  write_status complete 0
  echo "ONKOLOOP2026_RUN: COMPLETE | mode=$BENCH_MODE | model=$MODEL_TAG | stamp=$RUN_STAMP"
}

# ollama_up — start a private Ollama on a job-unique port and wait for it (steps 1, 4, 5).
ollama_up() {
  export OLLAMA_PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 20000))); export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
  export MPLCONFIGDIR="/tmp/onkoloop_${SLURM_JOB_ID:-manual}"; mkdir -p "$MPLCONFIGDIR" /scratch/suranap/logs
  [ "${SLURM_GPUS_ON_NODE:-1}" -gt 1 ] 2>/dev/null && export OLLAMA_SCHED_SPREAD=1   # spread big models across all allocated GPUs
  ollama serve >"/tmp/ollama_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 & OLLAMA_PID=$!
  trap '[ -n "${OLLAMA_PID:-}" ] && kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
  local probe="import sys,urllib.request
try: sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:${OLLAMA_PORT}/api/tags',timeout=3).status==200 else 1)
except Exception: sys.exit(1)"
  for _ in $(seq 1 60); do sleep 1; python -c "$probe" && return 0; done
  echo "Ollama did not start on $OLLAMA_PORT" >&2; return 1
}

# model_config SRC OUT TAG — copy the generator config with every role set to TAG (critic stays pinned).
model_config() {
  python - "$1" "$2" "$3" <<'PY'
import json, sys
from pathlib import Path
src, dst, tag = sys.argv[1:]
cfg = json.loads(Path(src).read_text())
cfg["project_name"] = "onkoloop2026_" + tag.replace(":", "_").replace("/", "_")
cfg["models"].update(local_general=tag, local_bio=tag, local_reasoning="nemotron-cascade-2:latest")
Path(dst).parent.mkdir(parents=True, exist_ok=True); Path(dst).write_text(json.dumps(cfg, indent=2) + "\n")
PY
}

# ---- frontier (Argo) arm helpers; every step's run_argo.sh uses these (login node, network only) ----
argo_models() { grep -v '^#' "$ARGO_TABLE" | awk -F'\t' 'NF {print $1"\t"($2==""?$1:$2)}'; }   # id <TAB> label
argo_env() {   # call once per run_argo.sh
  : "${ARGO_BASE_URL:?export ARGO_BASE_URL=http://localhost:<port>/v1 (tunnel open; see experiments/argo2026/README.md)}"
  export ARGO_API_KEY="${ARGO_API_KEY:-placeholder}" no_proxy="localhost,127.0.0.1,${no_proxy:-}" NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
}
par() { while [ "$(jobs -rp | wc -l)" -ge "$ARGO_CONCURRENCY" ]; do wait -n; done; "$@" & }   # throttled background job
slugify() { tr ':/. ' '____' <<<"$1" | tr -cd '[:alnum:]_-'; }
