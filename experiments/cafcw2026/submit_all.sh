#!/usr/bin/env bash
# Submit the check, two 45-task model x method x repeat arrays, and the collector.
set -euo pipefail
ONKOLOOP=/scratch/suranap/git_dir/OnKoLoop
BENCHMARK_ID="${BENCHMARK_ID:-cafcw2026_$(date +%Y%m%d_%H%M%S)}"
CHECK_JOB="$(sbatch --parsable --export=ALL,BENCHMARK_ID="$BENCHMARK_ID" "$ONKOLOOP/experiments/cafcw2026/00_check.sh")"
PAPER_JOB="$(sbatch --parsable --dependency=afterok:"$CHECK_JOB" --export=ALL,BENCHMARK_ID="$BENCHMARK_ID",BENCH_MODE=paper "$ONKOLOOP/experiments/cafcw2026/01_mode_array.sh")"
DATA_JOB="$(sbatch --parsable --dependency=afterok:"$CHECK_JOB" --export=ALL,BENCHMARK_ID="$BENCHMARK_ID",BENCH_MODE=paper+data "$ONKOLOOP/experiments/cafcw2026/01_mode_array.sh")"
COLLECT_JOB="$(sbatch --parsable --dependency=afterany:"$PAPER_JOB":"$DATA_JOB" --export=ALL,BENCHMARK_ID="$BENCHMARK_ID" "$ONKOLOOP/experiments/cafcw2026/02_collect.sh")"
echo "Benchmark ID: $BENCHMARK_ID"
echo "Check job:     $CHECK_JOB"
echo "Paper array:   $PAPER_JOB"
echo "Data array:    $DATA_JOB"
echo "Collector:     $COLLECT_JOB"
echo "Output root:   $ONKOLOOP/outputs/cafcw2026/$BENCHMARK_ID"
