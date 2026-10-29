#!/usr/bin/env bash
#SBATCH --job-name=cafcw_collect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/cafcw_collect_%j.out
#SBATCH --error=/scratch/suranap/logs/cafcw_collect_%j.err
set -euo pipefail
: "${BENCHMARK_ID:?BENCHMARK_ID is required}"
export ONKOLOOP=/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop
export MAMBA_ROOT_PREFIX=/scratch/suranap/micromamba
export PYTHONPATH="$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/cafcw_collect_${SLURM_JOB_ID:-manual}"
mkdir -p /scratch/suranap/logs "$MPLCONFIGDIR"
eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
ROOT="$ONKOLOOP/outputs/cafcw2026/$BENCHMARK_ID"
python "$ONKOLOOP/generator/scripts/compare_cafcw_models.py" --root "$ROOT" --out-dir "$ROOT/comparison"
echo "CAFCW2026_COMPARISON: $ROOT/comparison"
