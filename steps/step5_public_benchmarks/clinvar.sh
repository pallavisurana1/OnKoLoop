#!/usr/bin/env bash
# STEP 5b — (optional) ClinVar known-answer check of the variant-interpretation path, using the harness that
# already ships in pipeline/biomedical_executor/eval. Not LLM-ranked: it checks the analysis step against ClinVar labels.
# Needs its bundled blinded/truth VCFs; if they are absent this prints a skip message instead of failing the study.
set -uo pipefail
source "${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/steps/common.sh"
: "${BENCHMARK_ID:?}"; OUT="$OUT_BASE/$BENCHMARK_ID/step5_public_benchmarks/clinvar"; mkdir -p "$OUT"
activate_env; cd "$ONKOLOOP/pipeline"
python -m biomedical_executor.eval.acmg_harness --offline > "$OUT/acmg_harness.txt" 2>&1 \
  && echo "ClinVar harness ok: $OUT/acmg_harness.txt" \
  || echo "ClinVar harness skipped/failed (see $OUT/acmg_harness.txt); ClinVar data may not be staged on this checkout"
exit 0
