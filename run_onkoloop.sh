#!/usr/bin/env bash
# Run OnKoLoop on ONE paper. Works on a laptop/workstation with a GPU, or submits itself to SLURM.
#
#   bash run_onkoloop.sh --paper my_paper.pdf                        # default model, runs now
#   bash run_onkoloop.sh --paper my_paper.pdf --model qwen2.5:32b
#   bash run_onkoloop.sh --paper my_paper.pdf --slurm                # submit as a SLURM job (1 GPU)
#   bash run_onkoloop.sh --paper my_paper.pdf --data my_data.csv     # paper + your data
#   bash run_onkoloop.sh --quick --paper a.pdf [--paper b.pdf]       # fast: claims -> hypotheses -> journal tables/figures
#                                                                    #   (no executor; one or two papers; was run_help.sh)
#
# Options:  --paper FILE (required)   --model TAG (default nemotron-3-nano:30b)   --data FILE (switches to paper+data mode)
#           --method hybrid|...       --top-k N (default 2)   --out DIR (default outputs/single_run)   --slurm
#           --quick (fast mode; accepts --paper twice)
#           --prompt "text" | --prompt-file FILE   (default: neutral hypothesis-generation prompt)
# Needs: bash setup.sh already run; Ollama with the model pulled (bash setup.sh --with-models).
# Output: <out>/<timestamp>/ with report.md, report.pdf, report_detailed.*, generator/hypotheses.json
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; export ONKOLOOP="$HERE"
PAPER=""; PAPER2=""; QUICK=0; MODEL="${MODEL:-nemotron-3-nano:30b}"; DATA=""; METHOD=hybrid; TOPK=2; OUT="$HERE/outputs/single_run"; SLURM=0
PROMPT="Generate paper-grounded, computationally testable hypotheses from the attached paper. Separate source claims, alternative mechanisms, confounders, decisive tests, known evidence, and speculation."
while [ $# -gt 0 ]; do case "$1" in
  --paper) if [ -z "$PAPER" ]; then PAPER="$2"; else PAPER2="$2"; fi; shift 2;; --quick) QUICK=1; shift;; --model) MODEL="$2"; shift 2;; --data) DATA="$2"; shift 2;;
  --method) METHOD="$2"; shift 2;; --top-k) TOPK="$2"; shift 2;; --out) OUT="$2"; shift 2;;
  --prompt) PROMPT="$2"; shift 2;; --prompt-file) PROMPT="$(cat "$2")"; shift 2;; --slurm) SLURM=1; shift;;
  -h|--help) sed -n 2,16p "$0"; exit 0;; *) echo "unknown option $1 (see --help)" >&2; exit 2;; esac; done
[ -n "$PAPER" ] && [ -f "$PAPER" ] || { echo "give an existing PDF: --paper FILE" >&2; exit 2; }
PAPER="$(cd "$(dirname "$PAPER")" && pwd)/$(basename "$PAPER")"
if [ -n "$PAPER2" ]; then
  [ "$QUICK" = 1 ] || { echo "a second --paper is only supported with --quick" >&2; exit 2; }
  [ -f "$PAPER2" ] || { echo "second paper not found: $PAPER2" >&2; exit 2; }
  PAPER2="$(cd "$(dirname "$PAPER2")" && pwd)/$(basename "$PAPER2")"
fi
[ -n "$DATA" ] && DATA="$(cd "$(dirname "$DATA")" && pwd)/$(basename "$DATA")"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"

if [ "$SLURM" = 1 ]; then
  command -v sbatch >/dev/null || { echo "sbatch not found; run without --slurm" >&2; exit 1; }
  mkdir -p "$OUT/logs"; PF="$OUT/prompt.$(date +%s).txt"; printf '%s' "$PROMPT" > "$PF"
  exec sbatch --job-name=onkoloop --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=08:00:00 \
    --output="$OUT/logs/%j.out" --error="$OUT/logs/%j.err" --export=ALL,ONKOLOOP="$HERE" \
    --wrap "bash '$HERE/run_onkoloop.sh' --paper '$PAPER' --model '$MODEL' ${DATA:+--data '$DATA'} ${PAPER2:+--paper '$PAPER2'} $([ "$QUICK" = 1 ] && echo --quick) --method '$METHOD' --top-k '$TOPK' --out '$OUT' --prompt-file '$PF'"
fi

# ---- environment: reuse what setup.sh saved ----
[ -f "$HERE/config.local.sh" ] && source "$HERE/config.local.sh"
if [ -n "${CONDA_SH:-}" ] && [ -d "${ONKO_ENV:-/nonexistent}" ]; then set +u; source "$CONDA_SH"; conda activate "$ONKO_ENV"; set -u
elif ! python -c "import onko_loop" 2>/dev/null; then echo "OnKoLoop env not found. Run: bash setup.sh" >&2; exit 1; fi
TOOLS="${TOOLS:-$HOME/onkoloop_tools}"
export PATH="$TOOLS/ollama/bin:$PATH" OLLAMA_MODELS="${OLLAMA_MODELS:-$TOOLS/ollama_models}"
export BIOEXEC_KG="${BIOEXEC_KG:-$TOOLS/data/kg_subsets/requirements}" BIOEXEC_LAKE="${BIOEXEC_LAKE:-$TOOLS/data/biomni_lake}" \
       BIOEXEC_HARMONIZOME="${BIOEXEC_HARMONIZOME:-$TOOLS/data/harmonizome}" BIOMNI_DIR="${BIOMNI_DIR:-$TOOLS/Biomni}"
export PYTHONPATH="$HERE/pipeline:$HERE/generator:$BIOMNI_DIR${PYTHONPATH:+:$PYTHONPATH}"
export BIOEXEC_RALPH_ROUNDS="${BIOEXEC_RALPH_ROUNDS:-2}" BIOEXEC_METHOD_POLICY="$METHOD" \
       EXECUTOR_LLM_BACKEND=ollama EXECUTOR_LLM="$MODEL" BIOEXEC_ANALYSIS_BACKEND=generic
export MPLCONFIGDIR="${TMPDIR:-/tmp}/onkoloop_mpl_$$"; mkdir -p "$MPLCONFIGDIR"

# ---- Ollama: use a running server, else start a private one ----
STARTED=""
if [ -z "${OLLAMA_HOST:-}" ] && ! curl -fs http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  command -v ollama >/dev/null || { echo "ollama not found. Run: bash setup.sh --with-models" >&2; exit 1; }
  export OLLAMA_HOST="127.0.0.1:$((20000 + RANDOM % 20000))"
  ollama serve >"${TMPDIR:-/tmp}/onkoloop_ollama_$$.log" 2>&1 & STARTED=$!
  trap '[ -n "$STARTED" ] && kill "$STARTED" 2>/dev/null || true' EXIT
fi
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
for _ in $(seq 1 60); do curl -fs "http://$OLLAMA_HOST/api/tags" >/dev/null 2>&1 && break; sleep 1; done
curl -fs "http://$OLLAMA_HOST/api/tags" >/dev/null || { echo "Ollama not reachable at $OLLAMA_HOST" >&2; exit 1; }
ollama list | awk 'NR>1{print $1}' | grep -Fx "$MODEL" >/dev/null || { echo "Model $MODEL not pulled. Run: ollama pull $MODEL" >&2; exit 1; }

# ---- --quick: claims -> hypotheses -> journal tables + figures (the former run_help.sh) ----
if [ "$QUICK" = 1 ]; then
  STAMP="$(date +%Y%m%d_%H%M%S)"; QOUT="$OUT/quick_$STAMP"; mkdir -p "$QOUT"
  export PYTHONPATH="$HERE/generator${PYTHONPATH:+:$PYTHONPATH}"
  echo "[1/3] Extracting claims and generating hypotheses with $MODEL"
  XA=(--paper "$PAPER" --model "$MODEL" --chunk-chars "${CHUNK_CHARS:-12000}" --output "$QOUT/paper_analysis.json")
  [ -n "$PAPER2" ] && XA+=(--paper "$PAPER2")
  python "$HERE/generator/scripts/try_paper_extraction.py" "${XA[@]}"
  echo "[2/3] Running OnKoLoop validation, evidence, scoring, and reports"
  python -m onko_loop.cli run --paper-analysis "$QOUT/paper_analysis.json" --mode paper_only \
    --model-profile "${MODEL_PROFILE:-local_open_weight}" --out-dir "$QOUT/onkoloop" \
    $([ "${INTERNET:-0}" = 1 ] && echo --internet || echo --no-internet)
  echo "[3/3] Building journal tables and PNG plots"
  python "$HERE/generator/scripts/make_submission_artifacts.py" --run "$QOUT/onkoloop/hypotheses.json" --out-dir "$QOUT/journal_submission"
  echo; echo "DONE (quick). Hypotheses: $QOUT/onkoloop/hypotheses.json"; echo "  Journal artifacts: $QOUT/journal_submission"
  exit 0
fi

# ---- generator config with every role set to the chosen model ----
STAMP="$(date +%Y%m%d_%H%M%S)"; CFG="$OUT/$STAMP.config.json"
python - "$HERE/generator/configs/cafcw_five_model.json" "$CFG" "$MODEL" <<'PY'
import json, sys
from pathlib import Path
src, dst, tag = sys.argv[1:]
cfg = json.loads(Path(src).read_text())
cfg["project_name"] = "onkoloop_" + tag.replace(":", "_").replace("/", "_")
cfg["models"].update(local_general=tag, local_bio=tag)
Path(dst).write_text(json.dumps(cfg, indent=2) + "\n")
PY
MODE=paper; [ -n "$DATA" ] && MODE=paper+data
cd "$HERE/pipeline"
CMD=(python -m biomedical_executor.coscientist.cli --mode "$MODE" --paper "$PAPER" --prompt "$PROMPT"
     --backend ollama --model "$MODEL" --generator-config "$CFG" --method-policy "$METHOD"
     --model-profile local_open_weight --top-k "$TOPK" --stamp "$STAMP" --out-dir "$OUT")
[ -n "$DATA" ] && CMD+=(--data "$DATA")
echo "running: mode=$MODE model=$MODEL paper=$(basename "$PAPER")"
"${CMD[@]}"
RUN="$(ls -dt "$OUT"/*/run_* "$OUT"/run_* 2>/dev/null | head -1 || true)"
echo; echo "DONE. Results: ${RUN:-$OUT}"; echo "  start with report.pdf, then generator/hypotheses.json"
