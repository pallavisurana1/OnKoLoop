# First-use and repeatable HPC runs

This workflow stages OnKoLoop's Python environment, Ollama, local model weights, a cancer-focused
Harmonizome index, and the OptimusKG role subsets. Setup is idempotent. Each submitted paper job
checks the local data, the allocated GPU, Ollama startup, model availability, and OnKoLoop preflight
before analysis. It never silently substitutes a missing model or knowledge graph.

The workflow supports ALCF Polaris (PBS Pro) and UChicago Randi (SLURM). Shared storage locations
and scheduler settings are configurable; nothing is written into the Git checkout except run
outputs. Get permission and quota for the selected project/scratch filesystem before downloading
large model weights and graph data.

## 1. Configure a persistent data root

Keep the repository and downloaded resources on a filesystem visible to both login and compute
nodes. Start a shell with the settings for the cluster you will use.

**Polaris**

```bash
export ONKO_HPC_SITE=polaris
export ONKO_HPC_ROOT=/lus/grand/projects/<ALLOCATION>/onkoloop_tools
export ONKO_PBS_ACCOUNT=<ALCF_PROJECT>
```

**Randi**

```bash
export ONKO_HPC_SITE=randi
export ONKO_HPC_ROOT="$SCRATCH/onkoloop_tools"
export ONKO_KG_SLURM_PARTITION=<CPU_PARTITION>
export ONKO_SLURM_PARTITION=<GPU_PARTITION>
```

`ONKO_HPC_ROOT` holds the environment, Ollama executable, model blobs, and graph downloads.
You may also set `ONKOLOOP_ENV_PREFIX`, `ONKO_DATA_ROOT`, `ONKO_OLLAMA_ROOT`,
`OLLAMA_MODELS`, and the cluster's queue, GPU request, memory, CPU, and wall-time variables.
On Polaris set `ONKO_PBS_NGPUS` to the number of GPUs requested per node (default `1`).
On Randi the setup bootstraps micromamba under `ONKO_HPC_ROOT` if it is not already on `PATH`.
Polaris uses the site Conda module. Run `setup.sh` from the repository root or any directory.

## 2. First use: install/download and build local resources

```bash
bash experiments/hpc/setup.sh
```

By default this stages a seven-model comparison set plus `nomic-embed-text:latest`:
Qwen2.5 32B (baseline), Qwen3 30B-A3B (MoE), Qwen3 32B, DeepSeek R1 32B (reasoning),
GPT-OSS 20B (reasoning/MoE), Gemma 3 27B, and Mistral Small 3.2 24B. The mix compares a
baseline, an efficient MoE, dense general models, and reasoning-oriented candidates. None is
presumed scientifically best; compare them using fixed inputs, settings, and expert review.
The model roster is in `experiments/polaris_2026/models.tsv`. This full set can require well
over 100 GB of persistent storage. To stage a smaller initial shortlist, set a space-separated
subset first:

```bash
export ONKO_OLLAMA_MODEL_TAGS="qwen3:30b-a3b deepseek-r1:32b gpt-oss:20b nomic-embed-text:latest"
```

The 20–32B chat models are alternatives, not models to load concurrently. Quantized Ollama
weights at these sizes are a reasonable starting point on one 40 GB A100; start with 8K context and
measure memory/runtime before increasing it. One job/model is submitted at a time by `submit_paper.sh`.
To include the complete roster in a scheduler sweep, use the existing `experiments/polaris_2026/submit_sweep.sh`
after setup; that script submits one job per entry in `models.tsv`, so check site GPU quotas first.
Each local model key now also updates the generator's per-role model config, avoiding a misleading
run where only the executor uses the selected model. Setup mirrors the selected cancer profile from
Harmonizome locally and submits OptimusKG download/subset generation as a CPU data job. The latter
may take a while and needs substantial persistent storage. Once it finishes, confirm readiness:

```bash
bash experiments/hpc/check.sh
```

`check.sh` is read-only and exits nonzero if the Python environment, Ollama binary, required
OptimusKG subsets, or Harmonizome index is missing. If the KG job failed, inspect the scheduler
log under `$ONKO_HPC_ROOT/logs/` and rerun `bash experiments/hpc/submit_kg.sh`.

## 3. Every subsequent use: check, then submit a paper run

Use the same settings from step 1 in every login session. The submit command checks the staged
software and graph files before requesting a GPU. The job repeats critical checks after it starts.

```bash
export PAPER=/absolute/path/to/cancer_paper.pdf
export SUPP=/absolute/path/to/supplement.pdf   # optional; omit or set empty if none
bash experiments/hpc/submit_paper.sh
```

The default model is Qwen2.5 32B. Select another model that was downloaded during setup:

```bash
MODEL_KEY=qwen3-30b-a3b-ollama bash experiments/hpc/submit_paper.sh
MODEL_KEY=qwen3-32b-ollama bash experiments/hpc/submit_paper.sh
MODEL_KEY=deepseek-r1-32b-dgx bash experiments/hpc/submit_paper.sh
MODEL_KEY=gpt-oss-20b-ollama bash experiments/hpc/submit_paper.sh
MODEL_KEY=gemma3-27b-ollama bash experiments/hpc/submit_paper.sh
MODEL_KEY=mistral-small32-24b-ollama bash experiments/hpc/submit_paper.sh
```

The job uses one GPU by default, starts a private Ollama server on that node, confirms the exact model tag,
runs OnKoLoop's paper-mode preflight, and writes reports beneath `outputs/hpc/`. It does not claim
that a passed software/comparison gate establishes scientific validity. On Randi, set
`ONKO_SLURM_PARTITION` to a partition that grants the requested GPU. On Polaris, set the project
account and ensure the requested ALCF filesystems are available to the job.

## AirLLM and multi-GPU usage

AirLLM is optional (`HPC_INSTALL_AIRLLM=1` during setup) and is not the recommended A100 path for
20–32B models. Its core approach streams model layers from disk to reduce VRAM use; it does not
provide OnKoLoop with distributed multi-GPU inference or tensor parallelism. Expect substantial
disk I/O and low throughput. On a 40 GB A100, first benchmark a quantized Ollama model on one GPU.
For models that need multiple GPUs for throughput or fit, a tensor-parallel serving backend such
as vLLM is a separate integration and is not enabled by these scripts. AirLLM's headline ability
to load extremely large checkpoints is not a guarantee of practical speed, chat-template
compatibility, or scientific quality; verify each chosen model and the model/data license.

## What this does not install

The local graph setup covers OptimusKG subsets and Harmonizome. It does not download all
third-party databases, full OptimusKG source artifacts beyond those needed for the subset builder,
private datasets, or supplementary files for a paper. Those sources can be large or separately
licensed. The job reports Harmonizome as optional context and does not treat graph associations as
independent statistical validation. The paper and any supplement must be supplied by the user.

The repository does not have access to either cluster from this development session. Shell syntax
and local contracts can be tested here; the first scheduler submission, filesystem quota, module
availability, and live GPU/model checks must be verified on the chosen cluster before merging as
cluster-validated.
