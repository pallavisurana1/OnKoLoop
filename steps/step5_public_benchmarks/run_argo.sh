#!/usr/bin/env bash
# STEP 5a, frontier arm — SciFact evidence-labelling accuracy for each Argo model (login node).
set -uo pipefail
source "${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/steps/common.sh"
: "${BENCHMARK_ID:?}"; argo_env; activate_env
OUT="$OUT_BASE/$BENCHMARK_ID/step5_public_benchmarks/scifact"; DATA="$OUT_BASE/datasets/scifact"
test -s "$DATA/claims_dev.jsonl" || bash "$STEPS/step5_public_benchmarks/fetch_scifact.sh" || exit 1
argo_models | while IFS=$'\t' read -r ID LABEL; do
  SLUG="argo_$(slugify "$ID")"; mkdir -p "$OUT/$SLUG"
  python "$STEPS/lib/argo_tools.py" config --model "$ID" --base-url "$ARGO_BASE_URL" --api-key "$ARGO_API_KEY" --out "$OUT/$SLUG/config.json"
  par bash -c "python '$STEPS/step5_public_benchmarks/scifact_eval.py' --data-dir '$DATA' --config '$OUT/$SLUG/config.json' --out-dir '$OUT/$SLUG' --max-pairs '${SCIFACT_PAIRS:-300}' > '$OUT/$SLUG/log.txt' 2>&1; echo '$LABEL' > '$OUT/$SLUG/model_label.txt'"
done
wait; echo "STEP5 ARGO DONE: $OUT"
