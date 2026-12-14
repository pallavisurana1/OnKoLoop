#!/usr/bin/env bash
# Based on the user-provided CAFCW RCC local-Ollama check.
# Confirm gpuq access, account, model path, and current allocation limits first.
# This requests one GPU for a local model; do not use for hosted NIM calls.
#SBATCH --job-name=onkoloop_local
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=onkoloop_local_%j.out
#SBATCH --error=onkoloop_local_%j.err

set -euo pipefail

: "${PAPER:?Pass PAPER with sbatch --export}"
: "${ONKOLOOP_CONFIG:?Pass ONKOLOOP_CONFIG with sbatch --export}"
OUT_DIR="${OUT_DIR:-outputs/onkoloop-${SLURM_JOB_ID:-local}}"
OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

if [[ -n "${ONKOLOOP_VENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "$ONKOLOOP_VENV/bin/activate"
fi

command -v onkoloop >/dev/null || {
  echo "onkoloop is missing; install it in ONKOLOOP_VENV before submitting." >&2
  exit 127
}
command -v ollama >/dev/null || {
  echo "Ollama is missing from this compute-node environment." >&2
  exit 127
}

OLLAMA_PID=""
cleanup_ollama() {
  if [[ -n "$OLLAMA_PID" ]] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
  fi
}
trap cleanup_ollama EXIT
export OLLAMA_HOST
ollama serve >"${TMPDIR:-/tmp}/onkoloop-ollama-${SLURM_JOB_ID:-local}.log" 2>&1 &
OLLAMA_PID=$!

ready=0
for _ in $(seq 1 45); do
  if python - <<'PY'
import os
import urllib.request
url = "http://" + os.environ["OLLAMA_HOST"] + "/api/tags"
try:
    urllib.request.urlopen(url, timeout=2).close()
except Exception:
    raise SystemExit(1)
PY
  then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" != 1 ]]; then
  echo "Ollama did not become ready at $OLLAMA_HOST." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
onkoloop preflight --config "$ONKOLOOP_CONFIG" --check-model
onkoloop run --config "$ONKOLOOP_CONFIG" --paper "$PAPER" \
  --mode paper_only --no-internet --out-dir "$OUT_DIR"
