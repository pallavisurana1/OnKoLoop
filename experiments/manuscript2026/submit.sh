#!/usr/bin/env bash
# Submit manuscript experiments on Randi: one Slurm job per (model, task).
#
#   bash experiments/manuscript2026/submit.sh                       # all enabled models x all tasks
#   bash experiments/manuscript2026/submit.sh --tasks hypotheses --models local
#   bash experiments/manuscript2026/submit.sh --tasks scifact,pbench --models or-claude,or-gpt
#   bash experiments/manuscript2026/submit.sh --dry-run             # print sbatch commands only
#
# --models: all | local | hosted | frontier | open_hosted | comma-separated keys from models.tsv
# --tasks:  hypotheses,scifact,biodsa (default). pbench / biomni still exist but are not part of this study.
# Local (ollama) models get a GPU job with the model's ngpus; hosted models get a CPU job.
# GPU partition: auto-selected among $ONKO_AUTO_GPU_PARTITIONS (e.g. gpuq,sxmq) when set,
# otherwise ONKO_SLURM_PARTITION from hpc.env. CPU partition: ONKO_KG_SLURM_PARTITION.
# Re-running is safe: finished cells are skipped inside the job.
#
# Optional env: MS_PAPERS (':'-separated PDFs; default manuscript/ido1.pdf:manuscript/neoantigen.pdf)
#   MS_REPS (3)  MS_TIME_<TASK> (walltime, e.g. MS_TIME_PBENCH=2-00:00:00)
#   MS_ARGS_<TASK> (extra runner args, e.g. MS_ARGS_PBENCH="--source biodsa")  MS_ACCOUNT
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="$(cd "$HERE/../.." && pwd)"; export ONKOLOOP
source "$ONKOLOOP/experiments/hpc/paths.sh"

TASKS="hypotheses,scifact,biodsa"; SELECT="all"; DRY=0
while [[ $# -gt 0 ]]; do case "$1" in
  --tasks) TASKS="$2"; shift 2 ;; --models) SELECT="$2"; shift 2 ;; --dry-run) DRY=1; shift ;;
  -h|--help) sed -n 2,19p "$0"; exit 0 ;; *) echo "unknown option $1" >&2; exit 2 ;; esac; done

PY="${ONKOLOOP_ENV_PREFIX}/bin/python"; [[ -x "$PY" ]] || PY=python3
MS_ROOT="$ONKO_HPC_ROOT/manuscript2026"; LOGS="$MS_ROOT/logs"; mkdir -p "$LOGS"
PAPERS="${MS_PAPERS:-$ONKOLOOP/manuscript/ido1.pdf:$ONKOLOOP/manuscript/neoantigen.pdf}"
IFS=':' read -r -a PLIST <<<"$PAPERS"
for p in "${PLIST[@]}"; do [[ -s "$p" ]] || { echo "Paper not found: $p" >&2; exit 1; }; done

# key backend ngpus gres_type group, filtered by --models
mapfile -t ROWS < <(PYTHONPATH="$ONKOLOOP/generator" "$PY" - "$SELECT" <<'PY'
import os, sys
sys.path.insert(0, os.environ["ONKOLOOP"] + "/experiments/manuscript2026")
import common
sel = sys.argv[1]
models = common.load_registry()
groups = {"all": None, "local": {"local"}, "frontier": {"frontier"}, "open_hosted": {"open_hosted"}}
if sel == "hosted":
    chosen = [m for m in models.values() if m.hosted]
elif sel in groups:
    chosen = [m for m in models.values() if groups[sel] is None or m.group in groups[sel]]
else:
    keys = [k.strip() for k in sel.split(",") if k.strip()]
    bad = [k for k in keys if k not in models]
    if bad:
        sys.exit(f"unknown model keys: {bad}")
    chosen = [models[k] for k in keys]
for m in chosen:
    print(m.key, m.backend, m.ngpus, m.gres_type or "-", m.group)
PY
)
[[ ${#ROWS[@]} -gt 0 ]] || { echo "No models selected." >&2; exit 1; }

# Keep within the partition/QOS wall limit (MS_MAX_WALL, default 12 h = the "standard" QOS MaxWall on Randi).
# Runs resume, so a job that hits the limit just needs resubmitting.
default_time() { case "$1" in scifact) echo 12:00:00 ;; *) echo "${MS_MAX_WALL:-12:00:00}" ;; esac; }
ACCOUNT_ARGS=(); [[ -n "${MS_ACCOUNT:-}" ]] && ACCOUNT_ARGS=(--account="$MS_ACCOUNT")
LEDGER="$MS_ROOT/submitted.tsv"
[[ -f "$LEDGER" ]] || printf 'date\tjob_id\tmodel\ttask\tpartition\tgres\n' >"$LEDGER"

IFS=',' read -r -a TASK_LIST <<<"$TASKS"
for row in "${ROWS[@]}"; do
  read -r KEY BACKEND NGPUS GRES GROUP <<<"$row"
  for TASK in "${TASK_LIST[@]}"; do
    UP="$(tr '[:lower:]' '[:upper:]' <<<"$TASK")"
    TVAR="MS_TIME_$UP"; AVAR="MS_ARGS_$UP"
    WALL="${!TVAR:-$(default_time "$TASK")}"; ARGS="${!AVAR:-}"
    if [[ "$BACKEND" == ollama ]]; then
      (( NGPUS >= 1 )) || NGPUS=1
      REQ="gpu:$NGPUS"; [[ "$GRES" != "-" ]] && REQ="gpu:$GRES:$NGPUS"
      PART="${ONKO_SLURM_PARTITION:-}"
      if [[ -n "${ONKO_AUTO_GPU_PARTITIONS:-}" && "$GRES" == "-" ]]; then
        PART="$(python3 "$ONKOLOOP/experiments/cri/slurm_gpus.py" choose --gpus "$NGPUS" \
                 --partitions "$ONKO_AUTO_GPU_PARTITIONS" --walltime "$WALL" --memory "$((48 + 32 * NGPUS))G" \
                 2>/dev/null || echo "${ONKO_SLURM_PARTITION:-}")"
      fi
      RES=(--partition="$PART" --gres="$REQ" --cpus-per-task="$((8 * NGPUS))" --mem="$((48 + 32 * NGPUS))G")
    else
      PART="${ONKO_KG_SLURM_PARTITION:?set ONKO_KG_SLURM_PARTITION (CPU partition) in hpc.env}"
      REQ="-"; RES=(--partition="$PART" --cpus-per-task=8 --mem=24G)
    fi
    [[ -n "$PART" ]] || { echo "No partition for $KEY ($BACKEND); set ONKO_SLURM_PARTITION" >&2; exit 1; }
    CMD=(sbatch --parsable "${ACCOUNT_ARGS[@]}" "${RES[@]}" --time="$WALL" --job-name="ms_${TASK}_${KEY}"
         --output="$LOGS/%x_%j.out" --no-requeue
         --export=ALL,ONKOLOOP="$ONKOLOOP",MODEL_KEY="$KEY",MS_TASK="$TASK",MS_PAPERS="$PAPERS",MS_REPS="${MS_REPS:-3}",MS_ARGS="$ARGS",MS_RESULTS="$MS_ROOT/results"
         "$HERE/job.sh")
    if (( DRY )); then
      printf '%q ' "${CMD[@]}"; echo
    else
      JID="$("${CMD[@]}")"
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$JID" "$KEY" "$TASK" "$PART" "$REQ" | tee -a "$LEDGER"
    fi
  done
done
(( DRY )) || echo "Track: squeue -u $USER | grep ms_    Logs: $LOGS    Ledger: $LEDGER"
