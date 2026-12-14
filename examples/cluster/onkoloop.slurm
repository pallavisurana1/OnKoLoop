#!/usr/bin/env bash
# Submit with: sbatch --export=ALL,PAPER=/shared/paper.pdf,OUT_DIR=/shared/results \
#   examples/cluster/onkoloop.slurm
# Export ONKOLOOP_VENV and ONKOLOOP_CONFIG to use an existing environment/config.
# Store model API keys with your cluster's approved secret mechanism; do not hard-code them.
#SBATCH --job-name=onkoloop
#SBATCH --output=onkoloop-%j.out
#SBATCH --error=onkoloop-%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

: "${PAPER:?Pass PAPER=/shared/path/paper.pdf with sbatch --export}"
: "${ONKOLOOP_CONFIG:?Set ONKOLOOP_CONFIG to a shared OnKoLoop JSON config}"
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
