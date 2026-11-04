#!/usr/bin/env bash
# STEP 2, frontier arm — the 10 pair papers through OnKoLoop with each Argo model (login node, no GPU).
#   ARGO_BASE_URL=http://localhost:<port>/v1 BENCHMARK_ID=<id> bash steps/step2_retracted_pairs/run_argo.sh
set -uo pipefail
source "${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/steps/common.sh"
: "${BENCHMARK_ID:?}"; argo_env; activate_env
OUT="$OUT_BASE/$BENCHMARK_ID/step2_retracted_pairs"
tail -n +2 "$PAIRS_STAGE/pairs.tsv" | while IFS=$'\t' read -r CODE PAIR_ID PDF; do
  argo_models | while IFS=$'\t' read -r ID LABEL; do
    for R in $(seq 1 "$ARGO_REPEATS"); do
      CELL="${CODE}_$(slugify "$ID")_r${R}"
      [ -s "$OUT/status/$CELL.json" ] && grep -q '"complete"' "$OUT/status/$CELL.json" && continue
      par bash "$STEPS/lib/argo_cell.sh" "$ID" "$LABEL" paper "$PDF" "$CELL" "$OUT/status" "$OUT/argo_cells" "$R" \
        "{\"pair_code\":\"$CODE\",\"pair_id\":\"$PAIR_ID\",\"method_key\":\"hybrid\"}"
    done
  done
done
wait; echo "STEP2 ARGO DONE: $OUT/status"
