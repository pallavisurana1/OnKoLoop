#!/usr/bin/env bash
# Generic Slurm starter only. Confirm site account/partition/network policy first.
# For hosted NIM, model inference runs remotely and a CPU job is sufficient.
#SBATCH --job-name=onkoloop
#SBATCH --output=onkoloop-%j.out
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

: "${PAPER:?Pass PAPER with sbatch --export}"
: "${ONKOLOOP_CONFIG:?Pass ONKOLOOP_CONFIG with sbatch --export}"
OUT_DIR="${OUT_DIR:-outputs/slurm-${SLURM_JOB_ID:-local}}"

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
