#!/usr/bin/env bash
#SBATCH --job-name=onkoloop_run
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onkoloop_run_%j.out
#SBATCH --error=/scratch/suranap/logs/onkoloop_run_%j.err
# TOY RUN, THEN THE REAL DATA — the one entry point.
#
#   Stage 1 (free, minutes): the full offline test board — every suite on the stub
#           backend, including a $0 end-to-end run of the agentic loop. If this fails,
#           the job stops BEFORE spending GPU time. Skip with SKIP_TESTS=1.
#   Stage 2 (GPU): the real paper+data run via 02_gwasmeta_paper_data.sh — Ollama,
#           public-data resolution, the executor loop, verdicts, figures.
#
# Papers: point BUNDLE at a directory holding the main paper AND its supplementary PDF —
# both are folded into the same retrieval index and claim ledger. The supplement is
# recognized by filename (supplementary/supplement/supp/si); with exactly two PDFs the
# other one is the main paper. Or set PAPER=/path/main.pdf SUPP=/path/supp.pdf directly.
#
#   sbatch --export=ALL,BUNDLE=/scratch/suranap/OnKoLoop_generated_files/gwasmeta_bundle \
#     experiments/run.sh
set -euo pipefail

export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export BUNDLE="${BUNDLE:-/scratch/suranap/OnKoLoop_generated_files/gwasmeta_bundle}"

# ── resolve PAPER + SUPP from the bundle directory (unless given explicitly) ──────────
if [ -z "${PAPER:-}" ]; then
  [ -d "$BUNDLE" ] || { echo "BUNDLE dir not found: $BUNDLE (or pass PAPER=/path.pdf)" >&2; exit 1; }
  main=""; supp=""
  while IFS= read -r pdf; do
    base="$(basename "$pdf" | tr '[:upper:]' '[:lower:]')"
    case "$base" in
      *supplementary*|*supplement*|*_supp*|*-supp*|*_si.pdf|*-si.pdf) supp="$pdf" ;;
      *) if [ -n "$main" ]; then echo "Two candidate main papers in $BUNDLE ($main, $pdf) — pass PAPER= explicitly" >&2; exit 1; fi
         main="$pdf" ;;
    esac
  done < <(find "$BUNDLE" -maxdepth 1 -iname '*.pdf' | sort)
  [ -n "$main" ] || { echo "no main-paper PDF found in $BUNDLE" >&2; exit 1; }
  export PAPER="$main" SUPP="${supp:-}"
fi
echo "paper: $PAPER"
echo "supp : ${SUPP:-(none)}"

# ── stage 1: the toy board — prove the wiring for \$0 before touching the GPU ─────────
if [ "${SKIP_TESTS:-0}" != "1" ]; then
  echo; echo "== stage 1/2: offline test board (SKIP_TESTS=1 to skip) =="
  bash "$ONKOLOOP/experiments/archive/13_run_all_tests.sh"
else
  echo "== stage 1/2 skipped (SKIP_TESTS=1) =="
fi

# ── stage 2: the real run ─────────────────────────────────────────────────────────────
echo; echo "== stage 2/2: paper+data on the real model =="
exec bash "$ONKOLOOP/experiments/archive/02_gwasmeta_paper_data.sh"
