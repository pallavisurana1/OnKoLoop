#!/usr/bin/env bash
# Automatic Slurm partition and storage selection for experiments/onkoloop.sh (Randi/CRI).
# Read-only: uses sinfo, sbatch --test-only, df. Nothing is reserved.
# Reports go to stderr so callers can capture the chosen value with $(...).
#
# Storage folder is asked for; partitions are chosen automatically.
# Partition overrides:              ONKO_CPU_PARTITION=...  ONKO_GPU_PARTITION=...
# Pick partitions from a menu:      ONKO_INTERACTIVE=1 bash experiments/onkoloop.sh
# Charge test jobs to an account:   ONKO_SLURM_ACCOUNT=...

_log() { echo "$*" >&2; }

# "name|kind|state|timelimit|nodes|idle_cpus|gres" per partition (kind = gpu or cpu).
discover_partitions() {
  command -v sinfo >/dev/null 2>&1 || return 1
  sinfo -h -o '%R|%G|%a|%l|%D|%C' 2>/dev/null | awk -F'|' '
    { p=$1
      if (!(p in seen)) { seen[p]=1; order[++n]=p; state[p]=$3; tl[p]=$4; nodes[p]=0; idle[p]=0; gres[p]="" }
      nodes[p]+=$5; split($6, c, "/"); idle[p]+=c[2]
      if ($2 ~ /gpu/) { kind[p]="gpu"; if (index(gres[p], $2)==0) gres[p]=(gres[p]=="" ? $2 : gres[p]","$2) } }
    END { for (i=1;i<=n;i++) { p=order[i]
      printf "%s|%s|%s|%s|%s|%s|%s\n", p, (kind[p]=="gpu"?"gpu":"cpu"), state[p], tl[p], nodes[p], idle[p], (gres[p]==""?"-":gres[p]) } }'
}

# Return 0 if Slurm says this request could be scheduled on the partition.
partition_accepts() {
  local part="$1" kind="$2"
  local args=(--test-only --partition="$part" --cpus-per-task=8 --time=00:10:00 --wrap=true)
  if [[ "$kind" == gpu ]]; then args+=(--gres=gpu:1 --mem=64G); else args+=(--mem=32G); fi
  [[ -n "${ONKO_SLURM_ACCOUNT:-}" ]] && args+=(--account="$ONKO_SLURM_ACCOUNT")
  sbatch "${args[@]}" </dev/null 2>&1 | grep -qiE 'to start at|would start'
}

# Writable storage candidates: "path|free_kb|free_human".
discover_storage() {
  local c seen="" g
  local cands=("${SCRATCH:-}" "/scratch/$USER" "/gpfs/scratch/$USER" "/scratch/midway3/$USER")
  for g in $(id -Gn 2>/dev/null); do cands+=("/gpfs/data/$g" "/project/$g"); done
  cands+=("$HOME")
  for c in "${cands[@]}"; do
    [[ -n "$c" && -d "$c" && -w "$c" ]] || continue
    case " $seen " in *" $c "*) continue ;; esac
    seen="$seen $c"
    df -kP "$c" 2>/dev/null | awk -v p="$c" 'NR==2{printf "%s|%s|%.0fG\n", p, $4, $4/1048576}'
  done
}

# Numbered menu (only used when ONKO_INTERACTIVE=1 or nothing could be auto-selected).
choose_from() {
  local label="$1" def="$2"; shift 2
  local items=("$@") i ans n=$#
  { echo "$label"; for i in "${!items[@]}"; do printf '  %d) %s\n' "$((i+1))" "${items[$i]}"; done
    printf '  %d) other (type a value)\n' "$((n+1))"; } >&2
  while true; do
    read -r -p "Choice [${def}]: " ans; ans="${ans:-$def}"
    if [[ "$ans" =~ ^[0-9]+$ ]] && (( ans >= 1 && ans <= n )); then printf '%s' "${items[$((ans-1))]%% *}"; return 0; fi
    if [[ "$ans" =~ ^[0-9]+$ ]] && (( ans == n+1 )); then read -r -p "Enter value: " ans; printf '%s' "$ans"; return 0; fi
    [[ -n "$ans" && ! "$ans" =~ ^[0-9]+$ ]] && { printf '%s' "$ans"; return 0; }
    _log "Pick 1-$((n+1))."
  done
}

# pick_partition cpu|gpu -> prints the selected partition.
#  cpu: CPU-only partitions that are up, ranked by idle CPUs; first one Slurm accepts wins.
#       Falls back to an accepted GPU partition (with a warning) if no CPU-only one is accepted.
#  gpu: slurm_gpus.py choose (most estimated free GPUs + Slurm accepts); if no GPU is free right
#       now, the first accepted GPU partition (jobs will queue; submit-paper re-selects at submit time).
pick_partition() {
  local want="$1" override name kind state tl nodes idle gres all ranked sel="" rows=() fallback=""
  [[ "$want" == cpu ]] && override="${ONKO_CPU_PARTITION:-}" || override="${ONKO_GPU_PARTITION:-}"
  if [[ -n "$override" ]]; then _log "${want^^} partition: $override (from ONKO_${want^^}_PARTITION)"; printf '%s' "$override"; return; fi

  all="$(discover_partitions)" || all=""
  if [[ -z "$all" ]]; then
    read -r -p "sinfo unavailable; enter the ${want^^} partition: " name; printf '%s' "$name"; return
  fi
  # Up partitions only, sorted by idle CPUs (desc); for GPU, GPU partitions only.
  ranked="$(awk -F'|' -v w="$want" '$3=="up" && (w=="cpu" || $2=="gpu")' <<<"$all" | sort -t'|' -k6,6nr)"

  _log "Checking ${want^^} partitions with sbatch --test-only (nothing is reserved)..."
  while IFS='|' read -r name kind state tl nodes idle gres; do
    [[ -n "$name" ]] || continue
    if partition_accepts "$name" "$want"; then
      rows+=("$(printf '%-16s accepted  %-3s idle_cpus=%-6s time=%-11s gres=%s' "$name" "$kind" "$idle" "$tl" "$gres")")
      if [[ "$want" == cpu ]]; then
        if [[ "$kind" == cpu && -z "$sel" ]]; then sel="$name"; fi
        if [[ -z "$fallback" ]]; then fallback="$name"; fi
      else
        if [[ -z "$fallback" ]]; then fallback="$name"; fi
      fi
    else
      rows+=("$(printf '%-16s REJECTED  %-3s idle_cpus=%-6s time=%-11s gres=%s' "$name" "$kind" "$idle" "$tl" "$gres")")
    fi
  done <<<"$ranked"
  printf '  %s\n' "${rows[@]}" >&2

  if [[ "$want" == gpu && -n "${ONKOLOOP:-}" && -f "$ONKOLOOP/experiments/cri/slurm_gpus.py" ]]; then
    local allow
    allow="$(printf '%s\n' "${rows[@]}" | awk '$2=="accepted"{print $1}' | paste -sd, -)"
    if [[ -n "$allow" ]]; then
      sel="$(python3 "$ONKOLOOP/experiments/cri/slurm_gpus.py" choose --gpus 1 --partitions "$allow" 2>/dev/null)" || sel=""
    fi
    if [[ -z "$sel" && -n "$fallback" ]]; then
      sel="$fallback"; _log "  No GPU free right now; using $sel (jobs will queue until a GPU frees up)."
    fi
  elif [[ "$want" == cpu && -z "$sel" && -n "$fallback" ]]; then
    sel="$fallback"; _log "  WARNING: no CPU-only partition accepted the job; using $sel."
  fi

  if [[ "${ONKO_INTERACTIVE:-0}" == 1 || -z "$sel" ]]; then
    [[ -z "$sel" ]] && _log "  Could not auto-select a ${want^^} partition (none accepted a test job)."
    local def=1 i
    for i in "${!rows[@]}"; do [[ "${rows[$i]%% *}" == "$sel" ]] && def=$((i+1)); done
    choose_from "${want^^} partition:" "$def" "${rows[@]}"; return
  fi
  _log "  -> ${want^^} partition: $sel"
  printf '%s' "$sel"
}

# pick_storage -> asks you for the folder (ONKO_HPC_ROOT). Writable folders it can see are listed
# as hints; press Enter for the suggested one. Re-asks until the folder can be created and written.
pick_storage() {
  local list best="" rows=() path kb hum ans
  list="$(discover_storage)"
  if [[ -n "$list" ]]; then
    while IFS='|' read -r path kb hum; do rows+=("$(printf '%-40s free=%s' "$path" "$hum")"); done <<<"$list"
    _log "Writable folders found (hints):"; printf '  %s\n' "${rows[@]}" >&2
    best="$(awk -F'|' -v h="$HOME" '{ pri=($1==h)?0:1; print pri "|" $2 "|" $1 }' <<<"$list" | sort -t'|' -k1,1nr -k2,2nr | head -1 | cut -d'|' -f3)/onkoloop_tools"
  fi
  while true; do
    if [[ -n "$best" ]]; then read -r -p "Folder for models and data [$best]: " ans; ans="${ans:-$best}"
    else read -r -p "Folder for models and data: " ans; fi
    ans="${ans/#\~/$HOME}"
    [[ "$ans" == /* ]] || { _log "  Use an absolute path."; continue; }
    if mkdir -p "$ans" 2>/dev/null && [[ -w "$ans" ]]; then
      kb="$(df -kP "$ans" 2>/dev/null | awk 'NR==2{print $4}')"
      [[ -n "$kb" ]] && (( kb < 100*1048576 )) && _log "  WARNING: under 100G free at $ans; models + KG may not fit."
      printf '%s' "$ans"; return 0
    fi
    _log "  Cannot create or write to $ans; try another folder."
  done
}
