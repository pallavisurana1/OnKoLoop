#!/usr/bin/env bash
# Queue the one-time OptimusKG mirror/build on a compute node.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/paths.sh"
mkdir -p "$ONKO_HPC_ROOT/logs"

if [[ "$ONKO_HPC_SITE" == polaris ]]; then
  : "${ONKO_PBS_ACCOUNT:?Set ONKO_PBS_ACCOUNT to your ALCF project allocation}"
  qsub -A "$ONKO_PBS_ACCOUNT" -q "${ONKO_PBS_QUEUE:-debug}" \
    -l select=1:system=polaris -l walltime="${ONKO_KG_WALLTIME:-02:00:00}" \
    -l filesystems="${ONKO_PBS_FILESYSTEMS:-home:grand}" \
    -v "ONKOLOOP=$ONKOLOOP,ONKO_HPC_SITE=$ONKO_HPC_SITE,ONKO_HPC_ROOT=$ONKO_HPC_ROOT,ONKOLOOP_ENV_PREFIX=$ONKOLOOP_ENV_PREFIX,ONKO_DATA_ROOT=$ONKO_DATA_ROOT,BIOEXEC_KG=$BIOEXEC_KG,BIOEXEC_KG_EXEC=$BIOEXEC_KG_EXEC,OPTIMUSKG_CACHE_DIR=$OPTIMUSKG_CACHE_DIR" \
    -- bash "$SCRIPT_DIR/build_kg_job.sh"
else
  : "${ONKO_KG_SLURM_PARTITION:?Set ONKO_KG_SLURM_PARTITION to a CPU-capable Randi partition}"
  printf -v KG_COMMAND 'exec bash %q' "$SCRIPT_DIR/build_kg_job.sh"
  sbatch --parsable --partition="$ONKO_KG_SLURM_PARTITION" \
    --cpus-per-task="${ONKO_KG_CPUS:-8}" --mem="${ONKO_KG_MEMORY:-64G}" \
    --time="${ONKO_KG_WALLTIME:-04:00:00}" \
    --output="$ONKO_HPC_ROOT/logs/onkoloop_kg_%j.out" \
    --export=ALL --wrap="$KG_COMMAND"
fi
