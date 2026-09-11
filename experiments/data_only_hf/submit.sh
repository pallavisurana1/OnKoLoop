#!/usr/bin/env bash
# One independent job per downloaded checkpoint. Full/BF16 names from the download script.
set -euo pipefail
export ONKOLOOP="${ONKOLOOP:-/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop}"
export HF_MODELS="${HF_MODELS:-/scratch/suranap/hf_models}"
cd "$ONKOLOOP"
mkdir -p logs
for entry in gpt-oss-20b:1;
# gpt-oss-120b:4 nemotron-3.5-lightning-30b-a3b:4 qwen3.5-35b-a3b:4 k2-horizon-mova-36b-a4b:4 qwen3-coder-30b-a3b:4; 
do
  MODEL=${entry%:*}; TP=${entry##*:}
  if [[ ! -r "$HF_MODELS/$MODEL/config.json" ]]; then
    echo "SKIP (not downloaded): $MODEL"
    continue
  fi
  export MODEL TP
  if [[ "${1:-}" == --dry-run ]]; then
    echo "MODEL=$MODEL TP=$TP sbatch --gres=gpu:$TP experiments/data_only_hf/run.sbatch"
  else
    sbatch --export=ALL --gres="gpu:$TP" experiments/data_only_hf/run.sbatch
  fi
done

## srun --partition=gpuq --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=02:00:00 --pty bash; 
# cd /scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop
# micromamba activate onkoloop
# MODEL=gpt-oss-20b TP=1 bash experiments/data_only_hf/run.sbatch
# squeue --start -u "$USER"