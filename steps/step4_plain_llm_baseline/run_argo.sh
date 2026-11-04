#!/usr/bin/env bash
# STEP 4, frontier arm — plain-LLM baseline for each Argo model: GWASMeta (x ARGO_REPEATS) + the 10 pair papers.
# NOTE: the critic that scores the hypotheses is the same Argo model (all roles share one id); mention as a caveat.
set -uo pipefail
source "${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/steps/common.sh"
: "${BENCHMARK_ID:?}"; argo_env; activate_env
OUT="$OUT_BASE/$BENCHMARK_ID/step4_plain_llm_baseline"; mkdir -p "$OUT/status" "$OUT/configs"
cell() {   # KIND CODE PAIR_ID PDF ID LABEL R
  local KIND="$1" CODE="$2" PID="$3" PDF="$4" ID="$5" LABEL="$6" R="$7" SLUG; SLUG="$(slugify "$5")"
  local CELL="${CODE}_${SLUG}_r${R}" RUN_DIR="$OUT/cells/${CODE}_${SLUG}_r${R}" ST="complete"
  python "$STEPS/step4_plain_llm_baseline/plain_llm_baseline.py" --paper "$PDF" --config "$OUT/configs/argo_${SLUG}.json" \
    --out-dir "$RUN_DIR" --n "${BASELINE_N:-5}" > "$RUN_DIR.log" 2>&1 || ST="failed"
  test -s "$RUN_DIR/generator/hypotheses.json" || ST="failed"
  python "$STEPS/lib/argo_tools.py" status --out "$OUT/status/$CELL.json" --json "$(printf '{"experiment":"baseline","benchmark_id":"%s","mode":"paper","kind":"%s","pair_code":"%s","pair_id":"%s","model_key":"argo-%s","model_tag":"%s","model_label":"%s","method_key":"plain_llm","repeat":%s,"run_stamp":"%s","run_dir":"%s","status":"%s"}' "$BENCHMARK_ID" "$KIND" "$CODE" "$PID" "$SLUG" "$ID" "$LABEL" "$R" "$CELL" "$RUN_DIR" "$ST")"
}
mkdir -p "$OUT/cells"
argo_models | while IFS=$'\t' read -r ID LABEL; do
  python "$STEPS/lib/argo_tools.py" config --model "$ID" --base-url "$ARGO_BASE_URL" --api-key "$ARGO_API_KEY" --out "$OUT/configs/argo_$(slugify "$ID").json"
  for R in $(seq 1 "$ARGO_REPEATS"); do
    par cell gwasmeta GWASMeta "" "$GWAS_PAPER" "$ID" "$LABEL" "$R"
    tail -n +2 "$PAIRS_STAGE/pairs.tsv" | while IFS=$'\t' read -r CODE PAIR_ID PDF; do par cell pair "$CODE" "$PAIR_ID" "$PDF" "$ID" "$LABEL" "$R"; done
  done
done
wait; echo "STEP4 ARGO DONE: $OUT/status"
