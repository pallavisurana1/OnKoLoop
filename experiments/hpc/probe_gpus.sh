#!/usr/bin/env bash
# Can this cluster give one job 2 x ~40GB GPUs (needed for a 70B model under Ollama)?
# Run on a Randi LOGIN node. Read-only unless you pass --run.
#
#   bash experiments/hpc/probe_gpus.sh                  # partitions, GRES, limits, dry-run 2-GPU requests
#   bash experiments/hpc/probe_gpus.sh --run PARTITION  # also run a ~1 min 2-GPU job that prints nvidia-smi + topology
#   NGPUS=2 MEM_NEED_GB=80 bash experiments/hpc/probe_gpus.sh
#
# Answers:
#   1. Which partitions have GPUs, how many per node, which type/memory?
#   2. Do your account/QOS limits allow >=2 GPUs in one job?
#   3. Does the scheduler ACCEPT a 2-GPU request (sbatch --test-only)? Validity, not free capacity.
#   4. (--run) Do 2 GPUs really appear inside a job, with what memory and interconnect?
set -uo pipefail

NGPUS="${NGPUS:-2}"
MEM_NEED_GB="${MEM_NEED_GB:-80}"     # 70B Q4 (~43GB) + KV cache at 32k ctx
RUN_PART=""
if [[ "${1:-}" == "--run" ]]; then RUN_PART="${2:?usage: --run PARTITION}"; fi

command -v sinfo >/dev/null 2>&1 || { echo "SLURM not found: run this on the Randi login node." >&2; exit 2; }
hr() { printf '\n==== %s ====\n' "$*"; }

hr "1. Partitions with GPUs (partition|nodes|CPUs|mem MB|GRES|time limit|avail)"
sinfo -h -o "%P|%D|%c|%m|%G|%l|%a" 2>/dev/null | awk -F'|' '$5 ~ /gpu/' | column -t -s'|'

hr "2. Per-node GPU inventory (node|partition|GRES|state)"
sinfo -N -h -o "%N|%P|%G|%t" 2>/dev/null | awk -F'|' '$3 ~ /gpu/' | sort -u | head -60 | column -t -s'|'

hr "3. Your account/QOS limits that can cap GPUs per job"
sacctmgr -nP show assoc user="$USER" format=Account,Partition,QOS,MaxTRES,MaxTRESPerNode,GrpTRES 2>/dev/null | head -20 || echo "(sacctmgr unavailable)"
echo "--- QOS definitions"
sacctmgr -nP show qos format=Name,MaxTRESPerJob,MaxTRESPerUser,MaxWall,Priority 2>/dev/null | head -30 || true

hr "4. Partition-level limits"
GPU_PARTS="$(sinfo -h -o '%P|%G' | awk -F'|' '$2 ~ /gpu/ {gsub(/\*/,"",$1); print $1}' | sort -u)"
for p in $GPU_PARTS; do
  echo "--- $p"
  scontrol show partition "$p" 2>/dev/null | tr ' ' '\n' \
    | grep -E "^(MaxNodes|MaxTime|AllowQos|QoS|TRES|AllowGroups|MaxMemPerNode)=" | tr '\n' ' '
  echo
done

hr "5. Does the scheduler accept a ${NGPUS}-GPU job? (sbatch --test-only; nothing is queued)"
OK_PARTS=()
for p in $GPU_PARTS; do
  out="$(sbatch --test-only --partition="$p" --gres="gpu:${NGPUS}" --cpus-per-task=8 --mem=64G --time=00:10:00 --wrap='true' 2>&1)"
  if grep -qi "to start" <<<"$out"; then
    echo "OK      $p  -> $(tr '\n' ' ' <<<"$out" | cut -c1-110)"
    OK_PARTS+=("$p")
  else
    echo "REFUSED $p  -> $(tr '\n' ' ' <<<"$out" | cut -c1-150)"
  fi
done

hr "6. Verdict"
if ((${#OK_PARTS[@]})); then
  echo "YES: ${NGPUS}-GPU jobs are accepted on: ${OK_PARTS[*]}"
  echo "Check sections 1-2 that those nodes carry ~40GB GPUs, so ${NGPUS} x 40GB >= ${MEM_NEED_GB}GB."
  echo "Next: export ONKO_SLURM_PARTITION=<one of them> ONKO_SLURM_GPU_REQUEST=gpu:${NGPUS}"
else
  echo "NO: no GPU partition accepted gpu:${NGPUS}. See sections 3-5. Fallbacks:"
  echo "  - ask the Randi admins for a 2-GPU QOS/reservation"
  echo "  - use a 30-35B model (fits one 40GB GPU at 4-bit)"
  echo "  - use an API model for the large tier (non-sovereign; L2-blinded text only)"
fi

if [[ -n "$RUN_PART" ]]; then
  hr "7. Live ${NGPUS}-GPU job on $RUN_PART (waits for start; Ctrl-C to cancel)"
  OUT="${TMPDIR:-/tmp}/onkoloop_gpu_probe_$$.out"
  sbatch --wait --partition="$RUN_PART" --gres="gpu:${NGPUS}" --cpus-per-task=4 --mem=16G \
         --time=00:05:00 --output="$OUT" --export=ALL,NEED="$MEM_NEED_GB" --wrap='
    echo "host: $(hostname)  job: $SLURM_JOB_ID  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    echo "--- interconnect (NV# = NVLink; PHB/SYS = PCIe only: works, slower)"
    nvidia-smi topo -m
    echo "GPUs visible: $(nvidia-smi -L | wc -l)"
    nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits \
      | awk -v need="$NEED" "{t+=\$1} END {printf \"total GPU memory: %.0f GB (need %d GB) -> %s\n\", t/1024, need, (t/1024>=need ? \"OK\" : \"TOO SMALL\")}"
  '
  echo "--- job output ($OUT)"
  cat "$OUT" 2>/dev/null || echo "(no output file)"
fi
