#!/bin/bash

set -e

export HF_HOME=/scratch/suranap/hf_cache

BASE=/scratch/suranap/hf_models

mkdir -p "$BASE"
mkdir -p "$HF_HOME"

hf download openai/gpt-oss-120b \
  --local-dir "$BASE/gpt-oss-120b"

hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --local-dir "$BASE/nemotron-3.5-lightning-30b-a3b"

hf download Qwen/Qwen3.5-35B-A3B \
  --local-dir "$BASE/qwen3.5-35b-a3b"

hf download IFM/K2-Horizon-MoVA-36B-A4B \
  --local-dir "$BASE/k2-horizon-mova-36b-a4b"

hf download Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --local-dir "$BASE/qwen3-coder-30b-a3b"

hf download openai/gpt-oss-20b \
  --local-dir "$BASE/gpt-oss-20b"
  
echo "Downloads complete."

du -sh "$BASE"/*


# cd /scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop/experiments/archive/; bash 00_get_hf_models.sh