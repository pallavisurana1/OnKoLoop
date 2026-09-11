# Data-only Hugging Face runs

Copy this directory to `OnKoLoop/experiments/data_only_hf` on Randi.
Uses existing checkpoints in `/scratch/suranap/hf_models`; never downloads weights.
Default input: `/scratch/suranap/collaborators/odunsi/Alyssa_data/fc_T_cpm.csv`.
Outputs: `/scratch/suranap/collaborators/odunsi/Alyssa_data/onkoloop_data_only/<model>/<timestamp_job>/`.
Each run writes CSV descriptive statistics, a JSON profile with the first ten rows,
input SHA256, effective configuration, GPU/runtime details, server log, and OnKoLoop reports.
SLURM scheduler logs are in `OnKoLoop/logs`.

## Environment and launch

The batch script initializes micromamba and activates `onkoloop` on the allocated
GPU node before running Python or vLLM. It does not install or modify packages.
Set `ONKO_ENV` to override the environment name (or use an absolute environment
path). The default `MAMBA_ROOT_PREFIX` is `/scratch/suranap/micromamba`;
set `MAMBA_EXE` to the micromamba executable if it is not on PATH.
The environment needs OnKoLoop dependencies and a recent vLLM supporting the
downloaded architectures and reasoning parsers. vLLM can live separately: set
`VLLM=/path/to/vllm` and `PYTHON=/path/to/onkoloop/python` before submission.
If setting up a fresh GPU environment, activate it and install there:

```bash
python -m pip install vllm
python -m pip install -e /scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop/generator
```

```bash
cd /scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop
export ONKOLOOP="$PWD"
mkdir -p logs

# Inspect which downloaded checkpoints will be submitted:
bash experiments/data_only_hf/submit.sh --dry-run

# Submit all six downloaded checkpoints (missing ones are reported and skipped):
bash experiments/data_only_hf/submit.sh

# Or start just the smaller GPT-OSS model:
MODEL=gpt-oss-20b TP=1 sbatch --export=ALL --gres=gpu:1 experiments/data_only_hf/run.sbatch
```

## GPU allocations

These are conservative starting allocations for A100 **40 GB** and 16K context,
not measured guarantees. All GPUs for a job must be on the same node. Scripts use
the original full/BF16 directory names from your download script.

| Directory | A100 40 GB GPUs |
|---|---:|
| gpt-oss-20b | 1 |
| gpt-oss-120b | 4 |
| nemotron-3.5-lightning-30b-a3b | 4 |
| qwen3.5-35b-a3b | 4 |
| k2-horizon-mova-36b-a4b | 4 |
| qwen3-coder-30b-a3b | 4 |

Four GPUs leave runtime headroom for the full checkpoints. Do not silently use
these names for quantized replacements; specify the actual directory and record
that as a different configuration. The server loads each local config and fails
visibly if the installed vLLM or hardware cannot serve it. K2 enables its required
local custom model code. There is no fallback to a different model or remote API.

Serving references:
[GPT-OSS / A100](https://github.com/vllm-project/recipes/blob/main/OpenAI/GPT-OSS.md),
[Qwen3.5](https://recipes.vllm.ai/Qwen/Qwen3.5-35B-A3B),
[Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16),
[K2](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B).

## Interpretation

All LLM stages within a run use the same checkpoint. Retrieval uses OnKoLoop's
deterministic hashed embeddings. Generation uses temperature 0.25, seed 42 and a
4096-token completion budget; this is a controlled setting, not every model's
recommended benchmark setting. No literature lookup or remote model API is used.

This performs descriptive CSV analysis and runs OnKoLoop's existing data-only
hypothesis workflow. It does not execute model-generated analysis code. The existing
claim-ledger/comparison logic is paper-oriented and may mark data-only proposals
as unsupported or inconclusive; these are not validated biological findings.
The CSV has not been inspected on Randi. Orientation, column meanings, and sample
groups remain unconfirmed. CPM is not raw count input for DESeq2. A group comparison
needs a sample sheet and an explicit contrast. The profile's first ten rows are
illustrative, not selected by significance. Full numeric summaries are saved on disk.

Change input/output paths by exporting `DATA` and/or `OUTPUT_ROOT` before submission.
Failed server startup prints the tail of `vllm.log`; the job returns a failure rather
than emitting mock results. A successful real run has `result_paths.json`.
