#!/usr/bin/env bash
#SBATCH --job-name=cafcw_model
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --array=0-44%2
#SBATCH --output=/scratch/suranap/logs/cafcw_model_%A_%a.out
#SBATCH --error=/scratch/suranap/logs/cafcw_model_%A_%a.err
set -euo pipefail

: "${BENCHMARK_ID:?submit with experiments/cafcw_2026/submit_all.sh}"
: "${BENCH_MODE:?BENCH_MODE must be paper or paper+data}"
case "$BENCH_MODE" in paper|paper+data) ;; *) echo "Invalid BENCH_MODE=$BENCH_MODE" >&2; exit 2;; esac

export ONKOLOOP=/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop
export PAPER="$ONKOLOOP/inputs/papers/GWASMeta.pdf"
export MODEL_TABLE="$ONKOLOOP/experiments/cafcw_2026/models.tsv"
export METHOD_TABLE="$ONKOLOOP/experiments/cafcw_2026/methods.tsv"
export BENCH_ROOT="$ONKOLOOP/outputs/cafcw2026/$BENCHMARK_ID"
export PUBLIC_DATA="$BENCH_ROOT/public_data/paper_public_data.tsv"
export MAMBA_ROOT_PREFIX=/scratch/suranap/micromamba
export PATH="/scratch/suranap/ollama_bin/bin:$PATH"
export OLLAMA_MODELS=/scratch/suranap/ollama/models
OLLAMA_PORT=$((20000 + (${SLURM_JOB_ID:-1} % 20000)))
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_KG_EXEC=/scratch/suranap/hypoloop_data/kg_subsets/executor
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
export BIOEXEC_RALPH_ROUNDS=2
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/cafcw_${SLURM_ARRAY_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}"

REPEATS=3
METHODS=3
TASK_INDEX=${SLURM_ARRAY_TASK_ID:?submit as a Slurm array}
MODEL_INDEX=$((TASK_INDEX / (METHODS * REPEATS)))
WITHIN_MODEL=$((TASK_INDEX % (METHODS * REPEATS)))
METHOD_INDEX=$((WITHIN_MODEL / REPEATS))
REPEAT=$((WITHIN_MODEL % REPEATS + 1))
MODEL_LINE="$(sed -n "$((MODEL_INDEX + 1))p" "$MODEL_TABLE")"
test -n "$MODEL_LINE" || { echo "No model for array index $SLURM_ARRAY_TASK_ID" >&2; exit 2; }
IFS=$'\t' read -r MODEL_KEY MODEL_TAG MODEL_LABEL MODEL_AXIS <<<"$MODEL_LINE"
METHOD_LINE="$(sed -n "$((METHOD_INDEX + 1))p" "$METHOD_TABLE")"
test -n "$METHOD_LINE" || { echo "No method for array index $SLURM_ARRAY_TASK_ID" >&2; exit 2; }
IFS=$'\t' read -r METHOD_KEY METHOD_LABEL METHOD_DESCRIPTION <<<"$METHOD_LINE"
export BIOEXEC_METHOD_POLICY="$METHOD_KEY"
MODEL_SLUG="$(tr ':/. ' '____' <<<"$MODEL_TAG" | tr -cd '[:alnum:]_-')"
RUN_STAMP="${BENCHMARK_ID}_${METHOD_KEY}_${MODEL_SLUG}_r${REPEAT}"
MODE_ROOT="$BENCH_ROOT/$BENCH_MODE"
TASK_OUT_ROOT="$MODE_ROOT/cells/${METHOD_KEY}_${MODEL_SLUG}_r${REPEAT}"
RUN_DIR="$TASK_OUT_ROOT/$BENCH_MODE/run_$RUN_STAMP"
CONFIG_DIR="$BENCH_ROOT/configs"
CONFIG_PATH="$CONFIG_DIR/${BENCH_MODE//+/_}_${METHOD_KEY}_${MODEL_SLUG}_r${REPEAT}.json"
STATUS_DIR="$BENCH_ROOT/status"
STATUS_FILE="$STATUS_DIR/${BENCH_MODE//+/_}_${METHOD_KEY}_${MODEL_SLUG}_r${REPEAT}.json"
FIGURE_DIR="$BENCH_ROOT/figures/$BENCH_MODE/${METHOD_KEY}_${MODEL_SLUG}_r${REPEAT}"
mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR" "$CONFIG_DIR" "$STATUS_DIR" "$FIGURE_DIR"
echo "SLURM isolation: job=${SLURM_JOB_ID:-manual} restart=${SLURM_RESTART_COUNT:-0} ollama=$OLLAMA_HOST"
echo "Benchmark policy: $METHOD_KEY (explicit CLI + exported environment)"

# Refuse a stale RCC checkout that predates the validated-only routing guard. Without this,
# a nominally validated cell can enter generated code and request unrelated data such as GTEx.
python - "$ONKOLOOP/pipeline/biomedical_executor/coscientist/demo_pipeline.py" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1]).read_text()
required = ('elif method_policy == "validated":',
            '"produced_by": "validated_adapter_router"')
if any(token not in source for token in required):
    raise SystemExit("Stale/incompatible OnKoLoop checkout: validated-only routing guard missing")
print("ROUTING GUARD OK: validated cells cannot enter generic code generation")
PY

export MODEL_KEY MODEL_TAG MODEL_LABEL MODEL_AXIS METHOD_KEY METHOD_LABEL METHOD_DESCRIPTION REPEAT RUN_STAMP RUN_DIR CONFIG_PATH STATUS_FILE

eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"

CURRENT_STATUS=running
write_status() {
  STATUS_VALUE="$1" EXIT_VALUE="$2" python - <<'PY'
import json, os
from datetime import datetime, timezone
from pathlib import Path
p = Path(os.environ["STATUS_FILE"])
p.write_text(json.dumps({
    "benchmark_id": os.environ["BENCHMARK_ID"], "mode": os.environ["BENCH_MODE"],
    "model_key": os.environ["MODEL_KEY"], "model_tag": os.environ["MODEL_TAG"],
    "model_label": os.environ["MODEL_LABEL"], "model_axis": os.environ["MODEL_AXIS"],
    "method_key": os.environ["METHOD_KEY"], "method_label": os.environ["METHOD_LABEL"],
    "method_description": os.environ["METHOD_DESCRIPTION"],
    "repeat": int(os.environ["REPEAT"]), "run_stamp": os.environ["RUN_STAMP"],
    "run_dir": os.environ["RUN_DIR"], "status": os.environ["STATUS_VALUE"],
    "exit_code": int(os.environ["EXIT_VALUE"]),
    "updated_utc": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
}
cleanup() {
  rc=$?
  if test "$CURRENT_STATUS" != complete; then write_status failed "$rc"; fi
  if test -n "${OLLAMA_PID:-}"; then kill "$OLLAMA_PID" 2>/dev/null || true; fi
  exit "$rc"
}
trap cleanup EXIT
write_status running 0
export EXECUTOR_LLM_BACKEND=ollama
export EXECUTOR_LLM="$MODEL_KEY"
export BIOEXEC_ANALYSIS_BACKEND=generic

python - "$ONKOLOOP/generator/configs/cafcw_five_model.json" "$CONFIG_PATH" "$MODEL_TAG" <<'PY'
import json, sys
from pathlib import Path
source, target, swept = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
cfg = json.loads(source.read_text())
cfg["project_name"] = f"cafcw2026_{swept.replace(':', '_').replace('/', '_')}"
cfg["models"]["local_general"] = swept
cfg["models"]["local_bio"] = swept
cfg["models"]["local_reasoning"] = "nemotron-cascade-2:latest"
# local_fast intentionally remains nemotron-3-nano:4b for a common extraction path.
target.write_text(json.dumps(cfg, indent=2) + "\n")
PY

ollama serve >"/tmp/cafcw_ollama_${SLURM_JOB_ID}_${OLLAMA_PORT}.log" 2>&1 &
OLLAMA_PID=$!
probe="import sys,urllib.request
try: sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:${OLLAMA_PORT}/api/tags',timeout=3).status==200 else 1)
except Exception: sys.exit(1)"
for _ in $(seq 1 60); do sleep 1; python -c "$probe" && break; done
python -c "$probe" || { echo "Task-local Ollama did not start on port $OLLAMA_PORT" >&2; exit 1; }
ollama list | awk 'NR>1 {print $1}' | grep -Fx "$MODEL_TAG" >/dev/null

cd "$ONKOLOOP/pipeline"
PROMPT="CAFCW 2026 controlled benchmark. Generate paper-grounded, computationally testable cancer hypotheses from GWASMeta.pdf. Separate source claims, alternative mechanisms, confounders, decisive tests, known evidence, and speculation. Do not infer biological truth from model scores."
if test "$BENCH_MODE" = paper+data; then
  test -s "$PUBLIC_DATA" || { echo "Benchmark public data was not staged by check job" >&2; exit 1; }
  PROMPT=$'CAFCW 2026 controlled paper-plus-data benchmark. Analyze GWASMeta.pdf with the fixed NHGRI-EBI GWAS Catalog table automatically resolved from the paper. Use relation labels to separate source-publication recuration from phenotype-matched other publications; external comparison is not automatically independent replication. This is GWAS association data, not RNA-seq. Verify loci, effects and P values and assess cross-publication recurrence. Never substitute TCGA-LUAD or another cancer cohort. Do not claim individual-level validation from curated rows; mark unavailable mechanistic tests inconclusive. Keep source claims, computed checks, literature context and speculation separate.'
fi
CMD=(python -m biomedical_executor.coscientist.cli --mode "$BENCH_MODE" --paper "$PAPER"
  --prompt "$PROMPT"
  --backend ollama --model "$MODEL_KEY" --generator-config "$CONFIG_PATH"
  --method-policy "$METHOD_KEY"
  --model-profile local_open_weight --top-k "${TOP_K:-2}" --stamp "$RUN_STAMP" --out-dir "$TASK_OUT_ROOT")
if test "$BENCH_MODE" = paper+data; then
  CMD+=(--data "$PUBLIC_DATA")
fi
"${CMD[@]}"

test -s "$RUN_DIR/report.md"
test -s "$RUN_DIR/report.pdf"
test -s "$RUN_DIR/report_detailed.md"
test -s "$RUN_DIR/report_detailed.pdf"
HYPOTHESES_JSON="$RUN_DIR/generator/hypotheses.json"
test -s "$HYPOTHESES_JSON"
python "$ONKOLOOP/generator/scripts/make_paper_figures.py" hypotheses --input "$HYPOTHESES_JSON" --out-dir "$FIGURE_DIR"
if test "$BENCH_MODE" = paper+data; then
  python "$ONKOLOOP/generator/scripts/make_gwasmeta_public_figure.py" \
    --input "$PUBLIC_DATA" --out-dir "$FIGURE_DIR"
fi
CURRENT_STATUS=complete
write_status complete 0
echo "CAFCW2026_RUN: COMPLETE | mode=$BENCH_MODE | method=$METHOD_KEY | model=$MODEL_TAG | repeat=$REPEAT"
