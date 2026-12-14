#!/usr/bin/env bash
set -euo pipefail

ONKOLOOP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE="${ONKOLOOP_HPC_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/onkoloop/hpc.env}"
export ONKOLOOP ONKOLOOP_HPC_CONFIG="$CONFIG_FILE"
HPC_DIR="$ONKOLOOP/experiments/hpc"
# Slurm partition and storage discovery used by the Randi setup prompts.
source "$HPC_DIR/discover.sh"

prompt_value() {
  local label="$1" default="${2:-}" answer
  if [[ -n "$default" ]]; then
    read -r -p "$label [$default]: " answer
    printf '%s' "${answer:-$default}"
  else
    read -r -p "$label: " answer
    printf '%s' "$answer"
  fi
}

write_config() {
  local tmp="$CONFIG_FILE.tmp.$$"
  mkdir -p "$(dirname "$CONFIG_FILE")"
  umask 077
  {
    printf 'ONKO_HPC_SITE=%q\n' "$ONKO_HPC_SITE"
    printf 'ONKO_HPC_ROOT=%q\n' "$ONKO_HPC_ROOT"
    if [[ "$ONKO_HPC_SITE" == polaris ]]; then
      printf 'ONKO_PBS_ACCOUNT=%q\n' "$ONKO_PBS_ACCOUNT"
      printf 'ONKO_PBS_QUEUE=%q\n' "$ONKO_PBS_QUEUE"
      printf 'ONKO_PBS_FILESYSTEMS=%q\n' "$ONKO_PBS_FILESYSTEMS"
    else
      printf 'ONKO_KG_SLURM_PARTITION=%q\n' "$ONKO_KG_SLURM_PARTITION"
      printf 'ONKO_SLURM_PARTITION=%q\n' "$ONKO_SLURM_PARTITION"
    fi
  } >"$tmp"
  mv "$tmp" "$CONFIG_FILE"
}

configure() {
  local site default_root
  site="$(prompt_value 'Cluster (polaris or randi)')"
  case "$(printf '%s' "$site" | tr '[:upper:]' '[:lower:]')" in
    polaris)
      ONKO_HPC_SITE=polaris
      ONKO_PBS_ACCOUNT="$(prompt_value 'ALCF project/account')"
      ONKO_HPC_ROOT="$(prompt_value 'Persistent shared path for models and data (Grand recommended)')"
      ONKO_PBS_QUEUE="$(prompt_value 'PBS queue' 'debug')"
      ONKO_PBS_FILESYSTEMS="$(prompt_value 'PBS filesystems' 'home:grand')"
      ;;
    randi)
      ONKO_HPC_SITE=randi
      ONKO_HPC_ROOT="$(pick_storage)"   # asks; validates the folder is writable
      ONKO_KG_SLURM_PARTITION="$(pick_partition cpu)"
      ONKO_SLURM_PARTITION="$(pick_partition gpu)"
      echo "Using storage=$ONKO_HPC_ROOT cpu=$ONKO_KG_SLURM_PARTITION gpu=$ONKO_SLURM_PARTITION" >&2
      ;;
    *)
      echo "Choose polaris or randi." >&2
      return 2
      ;;
  esac

  write_config
  echo "Saved cluster settings to $CONFIG_FILE"
}

absolute_file() {
  local path="$1"
  [[ -s "$path" ]] || { echo "File is missing or empty: $path" >&2; return 1; }
  (cd "$(dirname "$path")" && printf '%s/%s\n' "$PWD" "$(basename "$path")")
}

run_paper() {
  local paper supp model_choice model_key
  paper="$(prompt_value 'Path to cancer-related paper (PDF or text)')"
  paper="$(absolute_file "$paper")"
  supp="$(prompt_value 'Supplement PDF or text file (optional; press Enter to skip)')"
  if [[ -n "$supp" ]]; then supp="$(absolute_file "$supp")"; fi

  cat <<'MODELS'
Choose a model downloaded during setup:
  1) Qwen2.5 32B
  2) DeepSeek R1 32B
  3) GPT-OSS 20B
MODELS
  model_choice="$(prompt_value 'Model number' '1')"
  case "$model_choice" in
    1) model_key=qwen2.5-32b-ollama ;;
    2) model_key=deepseek-r1-32b-dgx ;;
    3) model_key=gpt-oss-20b-ollama ;;
    *) echo "Choose 1, 2, or 3." >&2; return 2 ;;
  esac
  PAPER="$paper" SUPP="$supp" MODEL_KEY="$model_key" bash "$HPC_DIR/submit_paper.sh"
}

if [[ ! -s "$CONFIG_FILE" ]]; then
  echo "First use: configure the cluster and persistent storage."
  configure
fi

while true; do
  cat <<'MENU'

OnKoLoop cancer-paper workflow
  1) First-use setup (environment, Ollama models, OptimusKG)
  2) Check readiness
  3) Submit a cancer-paper run
  4) Change cluster or storage settings
  q) Quit
MENU
  choice="$(prompt_value 'Select an action')"
  case "$choice" in
    1) bash "$HPC_DIR/setup.sh" ;;
    2) bash "$HPC_DIR/check.sh" ;;
    3) run_paper ;;
    4) configure ;;
    q|Q) exit 0 ;;
    *) echo "Choose 1, 2, 3, 4, or q." >&2 ;;
  esac
done
