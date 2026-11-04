#!/usr/bin/env bash
# STEP 3, frontier arm — GWASMeta.pdf, paper and paper+data, each Argo model x ARGO_REPEATS (login node, no GPU).
#   ARGO_BASE_URL=http://localhost:<port>/v1 BENCHMARK_ID=<id> bash steps/step3_gwasmeta/run_argo.sh
set -uo pipefail
source "${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/steps/common.sh"
: "${BENCHMARK_ID:?}"; argo_env; activate_env
OUT="$OUT_BASE/$BENCHMARK_ID/step3_gwasmeta"; DATA="$OUT_BASE/$BENCHMARK_ID/step0_setup/public_data/paper_public_data.tsv"
for MODE in paper paper+data; do
  [ "$MODE" = paper+data ] && { test -s "$DATA" || { echo "run step 0 first ($DATA)" >&2; exit 1; }; }
  argo_models | while IFS=$'\t' read -r ID LABEL; do
    for R in $(seq 1 "$ARGO_REPEATS"); do
      CELL="argo_${MODE//+/_}_$(slugify "$ID")_r${R}"
      [ -s "$OUT/status/$CELL.json" ] && grep -q '"complete"' "$OUT/status/$CELL.json" && continue
      par bash "$STEPS/lib/argo_cell.sh" "$ID" "$LABEL" "$MODE" "$GWAS_PAPER" "$CELL" "$OUT/status" "$OUT/argo_cells" "$R" \
        '{"method_key":"hybrid"}' "$([ "$MODE" = paper+data ] && echo "$DATA")"
    done
  done
done
wait; echo "STEP3 ARGO DONE: $OUT/status"
