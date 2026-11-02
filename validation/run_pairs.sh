#!/usr/bin/env bash
# Submit the OnKoLoop paper pipeline for every fetched paper, saving results next to each paper.
# Usage: bash validation/run_pairs.sh MODEL_KEY [pair-substring]
#   LEVEL=L1 (default)  retraction/erratum markers stripped   (run blind_papers.py first)
#   LEVEL=L2            markers + headers/journal/reference list/title stripped
#   LEVEL=raw           the original PDF, retraction marks visible
# e.g. ONKO_SKIP_HARMONIZOME=1 LEVEL=L1 bash validation/run_pairs.sh qwen2.5-32b-ollama pair3
#   WITH_SUPP=1 (default) also passes the supplement text (supplement_blinded/<LEVEL>/supplement_<LEVEL>.txt); WITH_SUPP=0 skips it
# Results: <pair>/<flawed|comparator>/results/<LEVEL>/<MODEL_KEY>/ . Needs the cluster setup (experiments/onkoloop.sh).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_KEY="${1:?usage: run_pairs.sh MODEL_KEY [pair-substring]}"
ONLY="${2:-}"
LEVEL="${LEVEL:-L1}"
WITH_SUPP="${WITH_SUPP:-1}"
for side_dir in "$HERE"/pairs/*/flawed "$HERE"/pairs/*/comparator; do
  [[ -d "$side_dir" ]] || continue
  [[ -z "$ONLY" || "$side_dir" == *"$ONLY"* ]] || continue
  if [[ "$LEVEL" == raw ]]; then
    paper="$(ls "$side_dir"/paper/*.pdf 2>/dev/null | head -n1 || true)"
  else
    paper="$side_dir/paper_blinded/$LEVEL/paper_$LEVEL.txt"
    [[ -s "$paper" ]] || paper=""
  fi
  if [[ -z "$paper" ]]; then echo "skip (no $LEVEL input yet; run blind_papers.py): $side_dir"; continue; fi
  supp=""
  if [[ "$WITH_SUPP" == 1 ]]; then
    sl="$LEVEL"; [[ "$LEVEL" == raw ]] && sl=raw
    supp="$side_dir/supplement_blinded/$sl/supplement_$sl.txt"; [[ -s "$supp" ]] || supp=""
  fi
  out="$side_dir/results/$LEVEL/$MODEL_KEY"; mkdir -p "$out"
  echo "submit ($LEVEL): $paper ${supp:+ + $(basename "$supp")} -> $out"
  PAPER="$paper" SUPP="$supp" MODEL_KEY="$MODEL_KEY" OUT_DIR="$out" bash "$HERE/../experiments/hpc/submit_paper.sh"
done
