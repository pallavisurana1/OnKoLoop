#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_closed_loop
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_closed_loop_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_closed_loop_%j.err
# Closed-loop experiment with a REAL local Ollama model: paper+data generation with the
# dataset schema in view -> validated local DE -> deterministic predicted-vs-observed
# direction check -> judge (with direction/n/scope guards) -> ONE refinement round on
# refuted/ambiguous hypotheses (revisions re-execute the full spine) -> verdict write-back.
#
#   sbatch --export=ALL,PAPER=/path/paper.pdf,PAPER_DATA=/path/matrix.tsv 12_closed_loop_ollama.sh
#
# Optional:
#   CLINICAL=/path/clinical.tsv   sample metadata (else TCGA companion auto-fetch / barcodes)
#   MODEL=qwen3:8b                any registry key; default nemotron-nano-30b-dgx
#   BIOEXEC_ANALYSIS_BACKEND=local|clawbio|nextflow   validated DE route (default local)
#   BIOEXEC_REFINE_ROUNDS=1       refinement rounds (this script defaults ON: 1)
#   BIOEXEC_REFINE_MAX=3          refinable hypotheses per round
#
# Run 11_closed_loop_smoke.sh first (free, no GPU) — it proves the wiring so this job
# spends GPU time only on model behaviour.
set -euo pipefail

: "${PAPER:?Pass PAPER=/absolute/path/to/paper.pdf to sbatch}"
: "${PAPER_DATA:?Pass PAPER_DATA=/absolute/path/to/expression_matrix.tsv to sbatch}"
export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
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
export MODEL="${MODEL:-nemotron-nano-30b-dgx}"
export EXECUTOR_LLM="$MODEL"
export BIOEXEC_KG=/scratch/suranap/hypoloop_data/kg_subsets/requirements
export BIOEXEC_KG_EXEC=/scratch/suranap/hypoloop_data/kg_subsets/executor
export BIOEXEC_LAKE=/scratch/suranap/hypoloop_data/biomni_lake_staged
export BIOEXEC_HARMONIZOME=/scratch/suranap/hypoloop_data/harmonizome
export PYTHONPATH="$ONKOLOOP/pipeline:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
# The direction check needs a VALIDATED DE route (it reads the annotated result table);
# generic codegen produces no DE contract for it to check.
export BIOEXEC_ANALYSIS_BACKEND="${BIOEXEC_ANALYSIS_BACKEND:-local}"
export ONKOLOOP_NEXTFLOW="${ONKOLOOP_NEXTFLOW:-/scratch/suranap/hypoloop_data/nextflow}"
# THE CLOSED LOOP — on by default in this experiment (elsewhere it is opt-in, default 0).
export BIOEXEC_REFINE_ROUNDS="${BIOEXEC_REFINE_ROUNDS:-1}"
export BIOEXEC_REFINE_MAX="${BIOEXEC_REFINE_MAX:-3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/onkoloop_matplotlib_${SLURM_JOB_ID:-manual}}"
mkdir -p "$MPLCONFIGDIR" /scratch/suranap/logs
echo "SLURM isolation: job=${SLURM_JOB_ID:-manual} restart=${SLURM_RESTART_COUNT:-0} ollama=$OLLAMA_HOST"
echo "closed loop: refine_rounds=$BIOEXEC_REFINE_ROUNDS max_per_round=$BIOEXEC_REFINE_MAX de_backend=$BIOEXEC_ANALYSIS_BACKEND model=$MODEL"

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

probe='import os,urllib.request,sys
try:
    sys.exit(0 if urllib.request.urlopen("http://" + os.environ["OLLAMA_HOST"] + "/api/tags", timeout=3).status == 200 else 1)
except Exception: sys.exit(1)'
if ! python -c "$probe"; then
  ollama serve > "/tmp/ollama_${SLURM_JOB_ID:-manual}_${OLLAMA_PORT}.log" 2>&1 &
  OLLAMA_PID=$!
  for _ in $(seq 1 30); do sleep 1; python -c "$probe" && break; done
fi
python -c "$probe" || { echo "Ollama did not start at $OLLAMA_HOST"; exit 1; }

[ -f "$PAPER" ] || { echo "paper not found: $PAPER"; exit 1; }
[ -f "$PAPER_DATA" ] || { echo "PAPER_DATA not found: $PAPER_DATA"; exit 1; }
cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.coscientist.preflight --mode paper+data || exit 1

OUTPUT_ROOT="${OUTPUT_ROOT:-$ONKOLOOP/outputs/runs}"
OUT_DIR="${OUT_DIR:-$OUTPUT_ROOT}"
CMD=(python -m biomedical_executor.coscientist.cli --backend ollama --model "$MODEL"
     --generator-config "$ONKOLOOP/generator/configs/luad_single_model.json"
     --model-profile local_open_weight --top-k "${TOP_K:-3}" --out-dir "$OUT_DIR"
     --mode paper+data --paper "$PAPER" --data "$PAPER_DATA")
if [ -n "${SUPP:-}" ]; then
  [ -f "$SUPP" ] || { echo "SUPP not found: $SUPP"; exit 1; }
  CMD+=(--paper "$SUPP")
fi
if [ -n "${CLINICAL:-}" ]; then
  [ -f "$CLINICAL" ] || { echo "CLINICAL not found: $CLINICAL"; exit 1; }
  CMD+=(--data "$CLINICAL")
fi
CMD+=(--prompt "${PAPER_PROMPT:-Generate alternative, computationally testable cancer hypotheses from the paper; test them against the supplied data with named genes and expected directions.}")
printf 'Running:'; printf ' %q' "${CMD[@]}"; echo
"${CMD[@]}"

# ── closed-loop assertions: the loop must be OBSERVABLE in the artifacts, not assumed ──
RUN_ROOT="$(find "$OUT_DIR/paper+data" -maxdepth 1 -type d -name 'run_*' -print | sort | tail -n 1)"
[ -n "$RUN_ROOT" ] || { echo "no run folder produced" >&2; exit 1; }
echo "run root: $RUN_ROOT"
python - "$RUN_ROOT" <<'EOF'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])

gen = json.loads((root / "generator" / "hypotheses.json").read_text())
n_note = gen["run_meta"]["input_diagnostics"].get("context_note_characters") or 0
print(f"{'PASS' if n_note else 'FAIL'}  data-aware generation: context_note_characters={n_note}")

results = json.loads((root / "results.json").read_text())
checked = [r for r in results if isinstance(r.get("direction_check"), dict)
           and r["direction_check"].get("verdict") not in (None, "", "error")]
print(f"{'PASS' if checked else 'WARN'}  direction check ran on {len(checked)}/{len(results)} results")
for r in checked:
    dc = r["direction_check"]
    print(f"  {str(r.get('id','?'))[:8]}  status={r.get('status')}  judge={r.get('judge')}  "
          f"check={dc['verdict']} (decisive={dc.get('decisive')}, "
          f"{dc.get('n_match', 0)} match / {dc.get('n_contradict', 0)} contradict / "
          f"{dc.get('n_significant', 0)} significant of {dc.get('n_measured', 0)} measured)")

revisions = [r for r in results if r.get("refined_from")]
print(f"INFO  refinement revisions executed: {len(revisions)}")
for r in revisions:
    print(f"  {str(r.get('id','?'))[:8]} (iter {r.get('iteration')}) <- "
          f"{str(r.get('refined_from',''))[:8]}: status={r.get('status')}")

wb = root / "generator" / "hypotheses_with_verdicts.json"
if wb.exists():
    p = json.loads(wb.read_text())
    print(f"PASS  verdict write-back: {p['n_tested']}/{p['n_hypotheses']} tested; "
          f"counts={p['verdict_counts']}")
else:
    print("FAIL  hypotheses_with_verdicts.json missing")
    sys.exit(1)
if not n_note:
    sys.exit(1)
EOF
echo "ONKOLOOP_CLOSED_LOOP_OLLAMA: done — audit with generator/scripts/audit_manuscript_runs.py"
