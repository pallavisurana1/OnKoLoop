#!/usr/bin/env bash
# Compute-node entry point for one (model, task) cell. Submitted by submit.sh; not run directly.
# Env: MODEL_KEY, MS_TASK (hypotheses|scifact|pbench|biomni|biodsa), MS_PAPERS (':'-separated), MS_REPS, MS_ARGS
set -euo pipefail
# Slurm runs a *copy* of this script from /var/spool, so its own location is useless on the
# compute node. submit.sh passes the repo path as ONKOLOOP; fall back to the script dir otherwise.
if [[ -n "${ONKOLOOP:-}" && -f "$ONKOLOOP/experiments/hpc/paths.sh" ]]; then
  HERE="$ONKOLOOP/experiments/manuscript2026"
else
  HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  ONKOLOOP="$(cd "$HERE/../.." && pwd)"
fi
export ONKOLOOP
[[ -f "$ONKOLOOP/experiments/hpc/paths.sh" ]] || { echo "Cannot find the repo (ONKOLOOP=$ONKOLOOP)" >&2; exit 2; }
source "$ONKOLOOP/experiments/hpc/paths.sh"
: "${MODEL_KEY:?}" "${MS_TASK:?}"
SECRETS="${MS_SECRETS:-/scratch/$USER/onkoloop_secrets.env}"
# shellcheck disable=SC1090
[[ -f "$SECRETS" ]] && source "$SECRETS"
PYTHON="$ONKOLOOP_ENV_PREFIX/bin/python"
test -x "$PYTHON" || { echo "Python env missing: $PYTHON" >&2; exit 1; }
export PYTHONPATH="$ONKOLOOP/generator"
# HTTP checks use Python, not curl: curl can break when library paths change (libssl mismatch).
http_ok() {  # http_ok URL [POST-JSON]  -> exit 0 if the server answered (any HTTP status for GET reachability)
  "$PYTHON" - "$@" <<'PYH'
import sys, urllib.request, urllib.error
url = sys.argv[1]; data = sys.argv[2].encode() if len(sys.argv) > 2 else None
try:
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    urllib.request.urlopen(req, timeout=60 if data else 15)
except urllib.error.HTTPError:
    sys.exit(0 if data is None else 1)   # host reachable (e.g. 401/404) counts as reachable for GET
except Exception:
    sys.exit(1)
PYH
}          # deliberately replaces any module-provided PYTHONPATH
export MS_RESULTS="${MS_RESULTS:-$ONKO_HPC_ROOT/manuscript2026/results}"
export ONKO_DATA_ROOT MPLBACKEND=Agg
export PUBLIC_DATA_DIR="${PUBLIC_DATA_DIR:-$ONKO_DATA_ROOT/public}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/ms_mpl_${SLURM_JOB_ID:-$$}"; mkdir -p "$MPLCONFIGDIR"
export no_proxy="localhost,127.0.0.1,${no_proxy:-}" NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"

read -r BACKEND TAG NGPUS FREE < <("$PYTHON" - "$MODEL_KEY" <<'PY'
import os, sys
sys.path.insert(0, os.environ["ONKOLOOP"] + "/experiments/manuscript2026")
import common
m = common.get_model(sys.argv[1])
print(m.backend, m.model, m.ngpus, int(m.free_tier))
PY
)
# Free tiers allow only a few requests per minute: one request at a time, spaced out.
if [[ "$FREE" == 1 ]]; then
  case "$BACKEND" in gemini) GAP=6 ;; nim) GAP=1.5 ;; *) GAP=4 ;; esac
  export MS_WORKERS="${MS_WORKERS:-1}" MS_MIN_INTERVAL="${MS_MIN_INTERVAL:-$GAP}"
  echo "free-tier model: 1 worker, ${MS_MIN_INTERVAL}s between calls"
fi
echo "== $(date -Is) job=${SLURM_JOB_ID:-local} node=$(hostname) model=$MODEL_KEY backend=$BACKEND task=$MS_TASK"

# Hosted models and the hosted judge need outbound HTTPS from the compute node: check the hosts actually used.
host_for() { case "$1" in gemini) echo https://generativelanguage.googleapis.com ;; nim) echo https://integrate.api.nvidia.com/v1/models ;;
             openrouter) echo https://openrouter.ai/api/v1/models ;; *) echo "" ;; esac; }
JUDGE_BACKEND="$("$PYTHON" -c "import json,sys; m=json.load(open(sys.argv[1])).get('model',''); print('nim' if m.startswith('nvidia_nim/') else 'gemini' if m.startswith('gemini/') else 'openrouter' if m.startswith('openrouter/') else '')" "${MS_JUDGE_JSON:-$HERE/judge.json}" 2>/dev/null || true)"
for b in "$BACKEND" "$JUDGE_BACKEND"; do
  url="$(host_for "$b")"; [[ -n "$url" ]] || continue
  if ! http_ok "$url"; then
    echo "WARNING: $(hostname) cannot reach $url ($b)." >&2
    [[ "$b" == "$BACKEND" ]] && { echo "  This model's API is unreachable from the compute node; stopping." >&2; exit 3; }
    echo "  The judge API is unreachable; hypothesis scoring will fail." >&2
  fi
done

OLLAMA_PID=""
cleanup() { rc=$?; [[ -n "$OLLAMA_PID" ]] && kill "$OLLAMA_PID" 2>/dev/null; wait 2>/dev/null; exit "$rc"; }
trap cleanup EXIT
if [[ "$BACKEND" == ollama ]]; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
  export PATH="$ONKO_OLLAMA_ROOT/bin:$PATH"
  OLLAMA_LD="$ONKO_OLLAMA_ROOT/lib/ollama:${LD_LIBRARY_PATH:-}"   # only for the ollama binary itself
  export OLLAMA_MODELS
  JOB="${SLURM_JOB_ID:-$$}"; export OLLAMA_HOST="127.0.0.1:$((20000 + JOB % 20000))"
  export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}" OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-2}"
  export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}" OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-24h}"
  # Multi-GPU models: let Ollama split layers across every GPU Slurm gave us.
  if (( NGPUS > 1 )); then export OLLAMA_SCHED_SPREAD=1; fi
  OLOG="$ONKO_HPC_ROOT/manuscript2026/logs/ollama_${MODEL_KEY}_${JOB}.log"; mkdir -p "$(dirname "$OLOG")"
  echo "Ollama server log: $OLOG"
  LD_LIBRARY_PATH="$OLLAMA_LD" ollama serve >"$OLOG" 2>&1 & OLLAMA_PID=$!
  for _ in $(seq 1 120); do http_ok "http://$OLLAMA_HOST/api/tags" && break; sleep 1; done
  http_ok "http://$OLLAMA_HOST/api/tags" || { echo "Ollama did not start; last log lines:" >&2; tail -20 "$OLOG" >&2; exit 1; }
  echo "Ollama is up at $OLLAMA_HOST"
  for need in "$TAG" "${MS_EMBED_MODEL:-nomic-embed-text}"; do
    LD_LIBRARY_PATH="$OLLAMA_LD" ollama list | awk 'NR>1{print $1}' | grep -qE "^${need//./\\.}(:latest)?$" || {
      echo "Ollama model not pulled: $need  ->  ONKO_OLLAMA_MODEL_TAGS=\"$need\" bash experiments/hpc/setup_ollama.sh" >&2
      exit 1; }
  done
  # Warm-load once so the first measured call does not include weight loading.
  echo "Loading $TAG onto the GPU ..."
  http_ok "http://$OLLAMA_HOST/api/generate" "{\"model\":\"$TAG\",\"prompt\":\"ok\",\"stream\":false,\"options\":{\"num_predict\":1}}" \
    && echo "model loaded" || echo "WARNING: warm-up call failed (see $OLOG)"
  LD_LIBRARY_PATH="$OLLAMA_LD" ollama ps || true      # PROCESSOR column shows GPU split, e.g. "100% GPU"; "CPU/GPU" = did not fit in VRAM
  grep -iE "offload|layers|gpu|vram|cuda|error" "$OLOG" | tail -15 || true
fi

cd "$HERE"
read -r -a EXTRA <<<"${MS_ARGS:-}"
case "$MS_TASK" in
  hypotheses)
    IFS=':' read -r -a PAPERS <<<"${MS_PAPERS:?}"
    PARGS=(); for p in "${PAPERS[@]}"; do PARGS+=(--paper "$p"); done
    "$PYTHON" run_hypotheses.py --model "$MODEL_KEY" "${PARGS[@]}" --reps "${MS_REPS:-3}" "${EXTRA[@]}" ;;
  scifact)  "$PYTHON" run_scifact.py --model "$MODEL_KEY" "${EXTRA[@]}" ;;
  pbench)   "$PYTHON" run_pbench.py --model "$MODEL_KEY" "${EXTRA[@]}" ;;
  biomni)   "$PYTHON" run_biomnibench.py --model "$MODEL_KEY" "${EXTRA[@]}" ;;
  biodsa)   "$PYTHON" run_biodsa1k.py --model "$MODEL_KEY" "${EXTRA[@]}" ;;
  judge)    "$PYTHON" judge_hypotheses.py "${EXTRA[@]}" ;;   # MODEL_KEY = the judge's registry key (starts its Ollama)
  *) echo "unknown MS_TASK=$MS_TASK" >&2; exit 2 ;;
esac
echo "== $(date -Is) finished $MS_TASK $MODEL_KEY"
