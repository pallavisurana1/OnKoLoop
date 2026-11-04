#!/usr/bin/env bash
# Submit the WHOLE study from the RCC login node. One command, every step:
#
#   bash steps/submit_all.sh
#
#   step0  check + stage inputs                  step4  plain-LLM baseline (does OnKoLoop beat "just ask"?)
#   step1  claims JSON for every paper           step5  public benchmark (SciFact; ClinVar optional)
#   step2  flawed vs comparator pairs           step6  comparison tables + manuscript figures
#   step3  GWASMeta (paper, paper+data)
#
# Three model arms, each run through steps 2, 3, 4, 5:
#   base   5 Ollama models, 1 GPU each            (steps/models.tsv)
#   large  multi-GPU Ollama models, e.g. GPT-OSS 120B   (steps/models_large.tsv; INCLUDE_LARGE=0 to skip;
#          LARGE_GPUS=2 LARGE_MEM=160G LARGE_TIME=16:00:00 LARGE_CONC=1 set the SLURM request)
#   argo   frontier models via Argo, on the login node (SUBMIT_ARGO=1 ARGO_BASE_URL=http://localhost:<port>/v1)
# Skip steps:  SKIP="4 5" bash steps/submit_all.sh
set -euo pipefail
export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # this checkout, wherever it lives
source "$ONKOLOOP/steps/common.sh"
BENCHMARK_ID="${BENCHMARK_ID:-onko2026_$(date +%Y%m%d_%H%M%S)}"; export BENCHMARK_ID
SKIP=" ${SKIP:-} "; run() { [[ "$SKIP" != *" $1 "* ]]; }
ROOT="$OUT_BASE/$BENCHMARK_ID"; mkdir -p "$ROOT"
CONC="${ARRAY_CONCURRENCY:-2}"
sb() { sbatch --parsable "$@" | cut -d';' -f1; }
EXP="--export=ALL,BENCHMARK_ID=$BENCHMARK_ID"

# --- login-node staging (no GPU) -------------------------------------------------------------
activate_env 2>/dev/null || true
python "$STEPS/step0_setup/stage_pairs.py" --src "$PAIRS_SRC" --out-dir "$PAIRS_STAGE" --expect "$EXPECT_PAIRS"
cat "$PAIRS_STAGE/pairs.tsv"
if run 5; then bash "$STEPS/step5_public_benchmarks/fetch_scifact.sh" || echo "WARNING: SciFact not available; step 5 fails until fetch_scifact.sh succeeds"; fi

N_PAIR_PAPERS=$((2 * EXPECT_PAIRS)); K="$(count_rows "$METHOD_TABLE")"
S0=$(sb $EXP "$STEPS/step0_setup/run.sh"); DEP="--dependency=afterok:$S0"
ALL_JOBS=""; add() { ALL_JOBS="${ALL_JOBS:+$ALL_JOBS:}$1"; }
SUMMARY="step0 check            $S0"
if run 1; then S1=$(sb $DEP $EXP "$STEPS/step1_claims/run.sh"); add "$S1"; SUMMARY+=$'\n'"step1 claims           $S1"; fi

# submit_arm LABEL MODEL_TABLE CONC [extra sbatch args...] — steps 2,3,4,5 for one table of Ollama models
submit_arm() {
  local LABEL="$1" TABLE="$2" C="$3"; shift 3; local X=("$@")
  local M; M="$(count_rows "$TABLE")"; local E="--export=ALL,BENCHMARK_ID=$BENCHMARK_ID,MODEL_TABLE=$TABLE"
  local N2=$((N_PAIR_PAPERS * M * REPEATS_PAIRS)) N3=$((M * K * REPEATS_GWAS)) N4=$((M * REPEATS_GWAS + N_PAIR_PAPERS * M * REPEATS_PAIRS)) j
  if run 2; then j=$(sb $DEP "${X[@]}" --array=0-$((N2-1))%"$C" $E "$STEPS/step2_retracted_pairs/run_array.sh"); add "$j"; SUMMARY+=$'\n'"step2 [$LABEL] $j  ($N2 runs)"; fi
  if run 3; then
    j=$(sb $DEP "${X[@]}" --array=0-$((N3-1))%"$C" $E,BENCH_MODE=paper "$STEPS/step3_gwasmeta/run_array.sh"); add "$j"
    local j2; j2=$(sb $DEP "${X[@]}" --array=0-$((N3-1))%"$C" $E,BENCH_MODE=paper+data "$STEPS/step3_gwasmeta/run_array.sh"); add "$j2"
    SUMMARY+=$'\n'"step3 [$LABEL] $j / $j2  ($N3 runs per mode)"
  fi
  if run 4; then j=$(sb $DEP "${X[@]}" --array=0-$((N4-1))%"$C" $E "$STEPS/step4_plain_llm_baseline/run_array.sh"); add "$j"; SUMMARY+=$'\n'"step4 [$LABEL] $j  ($N4 runs)"; fi
  if run 5; then j=$(sb $DEP "${X[@]}" --array=0-$((M-1)) $E "$STEPS/step5_public_benchmarks/run_array.sh"); add "$j"; SUMMARY+=$'\n'"step5 [$LABEL] $j  ($M models)"; fi
}
submit_arm base "$MODEL_TABLE" "$CONC"
if [ "$INCLUDE_LARGE" = 1 ] && [ -s "$MODEL_TABLE_LARGE" ]; then
  submit_arm large "$MODEL_TABLE_LARGE" "$LARGE_CONC" --gres=gpu:"$LARGE_GPUS" --mem="$LARGE_MEM" --time="$LARGE_TIME" --job-name=onko_large
fi
S6=$(sb --dependency=afterany:"${ALL_JOBS:-$S0}" $EXP "$STEPS/step6_figures/run.sh")
cat <<MSG

Benchmark ID : $BENCHMARK_ID        Output root: $ROOT
$SUMMARY
step6 figures          $S6
Optional ClinVar check (after step0): bash $STEPS/step5_public_benchmarks/clinvar.sh
MSG

# --- frontier (Argo) arm: login node, after step0 has staged the public data ------------------
if [ "${SUBMIT_ARGO:-0}" = 1 ]; then
  : "${ARGO_BASE_URL:?set ARGO_BASE_URL for the Argo arm}"
  echo "Argo arm: waiting for step0 ..."; while squeue -h -j "$S0" 2>/dev/null | grep -q .; do sleep 30; done
  for s in 3 2 4 5; do run "$s" && bash "$STEPS/$(ls "$STEPS" | grep "^step$s")/run_argo.sh"; done
  echo "Argo done. Re-run step 6:  sbatch --export=ALL,BENCHMARK_ID=$BENCHMARK_ID $STEPS/step6_figures/run.sh"
fi
