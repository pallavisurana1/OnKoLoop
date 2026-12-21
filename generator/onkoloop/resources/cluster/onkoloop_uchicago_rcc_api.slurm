#!/usr/bin/env bash
# Based on the user-provided CAFCW RCC Slurm scripts.
# Confirm tier1q, allocation, runtime, paths, and network policy before use.
# Hosted NIM/OpenRouter performs inference remotely; this job requests no GPU.
# Do not place API keys in this file or on the sbatch command line.
#SBATCH --job-name=onkoloop_api
#SBATCH --partition=tier1q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=onkoloop_api_%j.out
#SBATCH --error=onkoloop_api_%j.err

set -euo pipefail

: "${PAPER:?Pass PAPER with sbatch --export}"
: "${ONKOLOOP_CONFIG:?Pass ONKOLOOP_CONFIG with sbatch --export}"
OUT_DIR="${OUT_DIR:-outputs/onkoloop-${SLURM_JOB_ID:-local}}"

if [[ -n "${ONKOLOOP_VENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "$ONKOLOOP_VENV/bin/activate"
fi

command -v onkoloop >/dev/null || {
  echo "onkoloop is missing; install it in ONKOLOOP_VENV before submitting." >&2
  exit 127
}

mkdir -p "$OUT_DIR"
onkoloop preflight --config "$ONKOLOOP_CONFIG"
onkoloop run --config "$ONKOLOOP_CONFIG" --paper "$PAPER" \
  --mode paper_only --no-internet --out-dir "$OUT_DIR"
