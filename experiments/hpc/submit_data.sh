#!/usr/bin/env bash
# Queue Harmonizome + Biomni-lake staging on a compute node (login nodes may kill long jobs).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/paths.sh"
mkdir -p "$ONKO_HPC_ROOT/logs"

if [[ "$ONKO_HPC_SITE" == polaris ]]; then
  : "${ONKO_PBS_ACCOUNT:?Set ONKO_PBS_ACCOUNT to your ALCF project allocation}"
  qsub -A "$ONKO_PBS_ACCOUNT" -q "${ONKO_PBS_QUEUE:-debug}" \
    -l select=1:system=polaris -l walltime="${ONKO_DATA_WALLTIME:-04:00:00}" \
    -l filesystems="${ONKO_PBS_FILESYSTEMS:-home:grand}" \
    -v "ONKOLOOP=$ONKOLOOP,ONKO_HPC_SITE=$ONKO_HPC_SITE,ONKO_HPC_ROOT=$ONKO_HPC_ROOT,ONKOLOOP_ENV_PREFIX=$ONKOLOOP_ENV_PREFIX,ONKO_DATA_ROOT=$ONKO_DATA_ROOT,BIOEXEC_HARMONIZOME=$BIOEXEC_HARMONIZOME,BIOEXEC_LAKE=$BIOEXEC_LAKE" \
    -- bash "$SCRIPT_DIR/build_data_job.sh"
else
  : "${ONKO_KG_SLURM_PARTITION:?Set ONKO_KG_SLURM_PARTITION to a CPU-capable Randi partition}"
  sbatch --parsable --partition="$ONKO_KG_SLURM_PARTITION" \
    --cpus-per-task="${ONKO_DATA_CPUS:-8}" --mem="${ONKO_DATA_MEMORY:-32G}" \
    --time="${ONKO_DATA_WALLTIME:-12:00:00}" \
    --output="$ONKO_HPC_ROOT/logs/onkoloop_data_%j.out" \
    --export=ALL "$SCRIPT_DIR/build_data_job.sh"
fi
