#!/usr/bin/env bash
# Randi/CRI entry point for the existing full OnKoLoop HPC workflow.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HPC="$ROOT/experiments/hpc"
ACTION="${1:-help}"
shift || true

case "$ACTION" in
  setup)
    export ONKO_HPC_SITE=randi
    exec bash "$HPC/setup.sh" "$@"
    ;;
  check)
    export ONKO_HPC_SITE=randi
    exec bash "$HPC/check.sh" "$@"
    ;;
  stage-data)
    export ONKO_HPC_SITE=randi
    exec bash "$HPC/submit_data.sh" "$@"
    ;;
  gpu-status)
    exec python3 "$ROOT/experiments/cri/slurm_gpus.py" status "$@"
    ;;
  submit-paper)
    export ONKO_HPC_SITE=randi ONKO_AUTO_GPU_PARTITION=1
    exec bash "$HPC/submit_paper.sh" "$@"
    ;;
  help|-h|--help)
    cat <<'HELP'
Usage: bash experiments/cri/run.sh ACTION

Actions:
  gpu-status   Show GPU totals and conservative idle-GPU estimates by partition
  setup        Install/check the environment and queue the one-time OptimusKG build
  check        Verify software and required local knowledge-graph files
  stage-data   Queue Harmonizome/Biomni data staging (optional; requires network)
  submit-paper Select a suitable GPU partition and submit a full paper pipeline run

Configure the Randi account, storage, and partitions first with:
  bash experiments/onkoloop.sh
HELP
    ;;
  *)
    echo "Unknown action: $ACTION (use 'help' to list actions)" >&2
    exit 2
    ;;
esac
