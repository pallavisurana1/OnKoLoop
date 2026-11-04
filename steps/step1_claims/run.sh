#!/usr/bin/env bash
#SBATCH --job-name=onko_step1
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/onko_step1_%j.out
#SBATCH --error=/scratch/suranap/logs/onko_step1_%j.err
# STEP 1 — manuscript PDF  ->  structured JSON of testable claims, for EVERY paper in the study
# (GWASMeta + the 10 validation-pair papers). One fixed model (STEP1_MODEL) so the claim sets are comparable.
# Output: $BENCH_ROOT/step1_claims/<paper_code>.json  +  claims_index.tsv + claims_overview.md
set -euo pipefail
source "${ONKOLOOP:-${SLURM_SUBMIT_DIR:-$PWD}}/steps/common.sh"
: "${BENCHMARK_ID:?submit with steps/submit_all.sh}"
BENCH_ROOT="$OUT_BASE/$BENCHMARK_ID"; OUT="$BENCH_ROOT/step1_claims"; mkdir -p "$OUT"
STEP1_MODEL="${STEP1_MODEL:-nemotron-3-nano:30b}"
activate_env; export EXECUTOR_LLM_BACKEND=ollama
model_config "$GEN_CONFIG_SRC" "$OUT/config.json" "$STEP1_MODEL"
ollama_up
ollama list | awk 'NR>1 {print $1}' | grep -Fx "$STEP1_MODEL" >/dev/null

# paper list: code <TAB> pdf
{ printf 'GWASMeta\t%s\n' "$GWAS_PAPER"; tail -n +2 "$PAIRS_STAGE/pairs.tsv" | cut -f1,3; } > "$OUT/papers.tsv"
while IFS=$'\t' read -r CODE PDF; do
  [ -s "$OUT/$CODE.json" ] && { echo "skip $CODE (done)"; continue; }
  echo "== $CODE: $PDF"
  python -m onko_loop.cli extract-paper --paper "$PDF" --with-claims --max-claims 14 \
    --config "$OUT/config.json" --out "$OUT/$CODE.json"
done < "$OUT/papers.tsv"
python "$STEPS/step1_claims/summarize_claims.py" --dir "$OUT" --pairs-dir "$PAIRS_STAGE"
echo "STEP1 DONE: $OUT"
