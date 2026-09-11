#!/usr/bin/env bash
#SBATCH --job-name=onko_data
#SBATCH --partition=gpuq
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --output=logs/data_%j.out
set -euo pipefail
: "${ONKOLOOP:=/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop}"
: "${HF_MODELS:=/scratch/suranap/hf_models}"
: "${DATA:=/scratch/suranap/collaborators/odunsi/Alyssa_data/fc_T_cpm.csv}"
: "${MODEL:?Pass model directory name as MODEL}"
: "${TP:?Pass GPU count as TP}"
# SLURM starts a noninteractive shell: activate on the allocated GPU node.
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
: "${ONKO_ENV:=onkoloop}"
MAMBA_BIN="${MAMBA_EXE:-$(command -v micromamba || true)}"
if [[ ! -x "$MAMBA_BIN" ]]; then
  MAMBA_BIN="$MAMBA_ROOT_PREFIX/bin/micromamba"
fi
[[ -x "$MAMBA_BIN" ]] || { echo 'micromamba not found; set MAMBA_EXE to its executable path'; exit 1; }
MAMBA_HOOK=$("$MAMBA_BIN" shell hook --shell bash)
eval "$MAMBA_HOOK"
micromamba activate "$ONKO_ENV"
echo "Activated environment on $(hostname): $CONDA_PREFIX"
: "${PYTHON:=python}"
: "${VLLM:=vllm}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
unset ONKO_LOOP_MODEL_PROFILE ONKO_LOOP_PROVIDER ONKO_LOOP_INTERNET
CHECKPOINT="$HF_MODELS/$MODEL"
[[ -r "$CHECKPOINT/config.json" && -r "$DATA" ]] || { echo 'Missing checkpoint/config.json or CSV'; exit 1; }
: "${OUTPUT_ROOT:=$(dirname "$DATA")/onkoloop_data_only}"
OUT="$OUTPUT_ROOT/${MODEL}/$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-$$}"
mkdir -p "$OUT"
"$PYTHON" -c 'import torch; import sys; n=torch.cuda.device_count(); print("Visible GPUs:", n); sys.exit(0 if n >= int(sys.argv[1]) else 1)' "$TP"
nvidia-smi > "$OUT/gpus.txt"
"$VLLM" --version > "$OUT/vllm_version.txt"
"$PYTHON" "$ONKOLOOP/experiments/data_only_hf/run_data.py" --data "$DATA" --out "$OUT" --checkpoint "$CHECKPOINT" --profile-only
PORT=$($PYTHON -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
EXTRA=()
case "$MODEL" in
  gpt-oss-*) EXTRA+=(--reasoning-parser openai_gptoss) ;;
  qwen3.5-*) EXTRA+=(--reasoning-parser qwen3) ;;
  nemotron-3.5-*) EXTRA+=(--reasoning-parser nemotron_v3) ;;
  k2-*) EXTRA+=(--reasoning-parser k2_horizon --trust-remote-code) ;;
esac
"$VLLM" serve "$CHECKPOINT" --host 127.0.0.1 --port "$PORT" \
  --served-model-name onkoloop-local --tensor-parallel-size "$TP" \
  --max-model-len 16384 --max-num-seqs 1 --gpu-memory-utilization 0.90 \
  "${EXTRA[@]}" > "$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT
READY=0
for ((i=0; i<360; i++)); do
  kill -0 "$SERVER" 2>/dev/null || { tail -n 60 "$OUT/vllm.log"; exit 1; }
  if curl --noproxy '*' -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then READY=1; break; fi
  sleep 5
done
[[ "$READY" == 1 ]] || { echo "Server startup timed out: $OUT/vllm.log"; exit 1; }
"$PYTHON" "$ONKOLOOP/experiments/data_only_hf/run_data.py" --data "$DATA" \
  --out "$OUT" --checkpoint "$CHECKPOINT" --port "$PORT"
echo "Completed: $OUT"
