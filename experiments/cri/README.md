# OnKoLoop on UChicago Randi/CRI

This folder is the Randi-specific entry point to the existing full OnKoLoop HPC
workflow. It uses Slurm and local Ollama inference on an allocated GPU node. The
GPU helper reports an availability snapshot and selects a suitable partition;
Slurm assigns the actual GPU when the submitted job starts.

Cluster names, account access, partitions, modules, quotas, and outbound network
policy can change. Confirm your current Randi/CRI access with RCC before setup.
The historical `tier1q`/`gpuq` values are examples, not assumptions in these scripts.

## One-time configuration

From an RCC login node with this repository available:

```bash
bash experiments/onkoloop.sh
```

Choose **Randi**, enter your persistent shared storage path, and provide the
CPU-capable partition used to stage the knowledge graph and the GPU partition
used for paper runs. The settings are saved outside the checkout at
`~/.config/onkoloop/hpc.env`. Then exit the menu.

Check which GPU partitions and nodes Slurm currently reports:

```bash
bash experiments/cri/run.sh gpu-status
bash experiments/hpc/probe_gpus.sh
```

The first command estimates unallocated GPUs from Slurm's configured and
allocated GPU TRES, including partially allocated nodes. The second
reports GPU inventory, account/QOS limits, and whether Slurm accepts a
test-only request. Both are read-only; neither reserves a GPU.

## Run the full workflow

Run each stage from the repository root on the Randi login node:

```bash
# 1. Create the shared Python environment, stage Ollama model weights, and
#    submit the one-time OptimusKG build.
bash experiments/cri/run.sh setup

# 2. Check setup output and queued jobs.
squeue -u "$USER"
source "${ONKOLOOP_HPC_CONFIG:-$HOME/.config/onkoloop/hpc.env}"
ls -lt "$ONKO_HPC_ROOT/logs"

# 3. Once the OptimusKG build finishes, confirm readiness.
bash experiments/cri/run.sh check

# 4. Optional: stage Biomni and Harmonizome resources. This requires network
#    access and may take time/storage; submit only if your study needs them.
bash experiments/cri/run.sh stage-data

# 5. Submit the full paper -> hypotheses -> requirements -> data/provisioning ->
#    analysis -> report workflow. Replace paths with files on shared storage.
PAPER=/shared/path/to/paper.pdf \
MODEL_KEY=qwen2.5-32b-ollama \
bash experiments/cri/run.sh submit-paper
```

The submit wrapper selects the model's default GPU count, looks for a GPU
partition with enough estimated available GPUs, checks the request with
`sbatch --test-only`, and submits through the existing
`experiments/hpc/submit_paper.sh`/`run_paper_job.sh` pipeline. Supported model
keys and model-to-GPU defaults are documented in
[`experiments/hpc/README.md`](../hpc/README.md). Override `ONKO_NGPUS` when the
model needs a different count.

Automatic partition selection is based on a snapshot of Slurm's configured and
allocated GPU TRES. It selects a partition, not a physical GPU; Slurm makes the
authoritative allocation when the job starts and may queue it if capacity
changes. To use the partition saved during setup instead, submit directly:

```bash
PAPER=/shared/path/to/paper.pdf \
MODEL_KEY=qwen2.5-32b-ollama \
bash experiments/hpc/submit_paper.sh
```

For a fixed GPU count, set `ONKO_NGPUS`. For explicit partition selection, set
`ONKO_AUTO_GPU_PARTITION=0` and configure `ONKO_SLURM_PARTITION`.
To limit automatic selection to approved partitions, set
`ONKO_AUTO_GPU_PARTITIONS=partition_a,partition_b` before submitting.

## Track and review results

```bash
squeue -u "$USER"
sacct -X -u "$USER" --format=JobID,JobName,Partition,State,Elapsed,ExitCode
```

Job logs and outputs are written under the persistent `ONKO_HPC_ROOT` configured
during setup. Run [notebook 03: Human validation](../../notebooks/03_human_validation.ipynb)
on the generated hypotheses to create expert rating and pairwise-choice sheets.
Review the input provenance, evidence, analysis code, and report; model output
and successful job completion are not scientific validation.

## GPU commands

Useful read-only Slurm commands from the login node:

```bash
sinfo -N -o '%P %N %T %G'       # node state and configured GPU resources
squeue -u "$USER"                # your queued/running jobs
scontrol show partition gpuq     # replace with a partition you are allowed to query
sbatch --test-only --partition=gpuq --gres=gpu:1 \
  --cpus-per-task=8 --mem=64G --time=00:10:00 --wrap=true
```

`sbatch --test-only` validates a request; it does not reserve resources. Avoid
running `nvidia-smi` on login nodes. The batch job runs `nvidia-smi` after Slurm
allocates GPUs, and Slurm sets `CUDA_VISIBLE_DEVICES` for the job.
