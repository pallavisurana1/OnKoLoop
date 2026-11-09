# Guided cancer-paper runs on HPC

The guided workflow supports ALCF Polaris (PBS Pro) and UChicago Randi (SLURM). It installs
OnKoLoop's Python environment, downloads three Ollama models, stages the required
OptimusKG subsets as a CPU job, checks readiness, and submits each paper run to a GPU job.
Cluster settings are stored in `~/.config/onkoloop/hpc.env`; downloaded software, models, data,
logs, and run results live under the persistent storage path you choose. Neither is stored in the
Git checkout.

## Prerequisites

- A clone of this repository accessible from both login and compute nodes.
- A persistent shared storage location with enough quota for the Python environment, OptimusKG,
  and model weights. A 20–32B model can require tens of gigabytes; selecting all three requires
  more storage.
- Permission to use the chosen Polaris allocation/queue or Randi CPU and GPU partitions.
- Network access on the login node for environment/model downloads and from run jobs for Europe PMC
  literature lookups.

## First use and every later run

From the repository root, run:

```bash
bash experiments/onkoloop.sh
```

On first use it asks for the cluster, allocation/partitions, and shared storage path. The setup
downloads Qwen2.5 32B, DeepSeek R1 32B, and GPT-OSS 20B, so budget persistent storage accordingly.
The script remembers cluster settings outside the repository. Choose **First-use setup** to create
the environment, download the models, and queue the OptimusKG build. The KG build can take time;
check its PBS/SLURM output under the configured
`logs/` directory, then choose **Check readiness**.

For later runs, launch the same command, choose **Check readiness**, then **Submit a cancer-paper
run**. Enter a local PDF or text paper, optionally a supplementary PDF or text file, and one of the
models downloaded during setup. Each job verifies the exact model and required graph files before
running. Reports and run artifacts are written beneath `outputs/` in your configured persistent
storage. The run includes `generator/evidence_map.md` (a Mermaid map linking source claims and
retrieved passages to hypotheses and tests, plus retained excerpts and concise evidence notes)
and the graph data in `generator/evidence_graph.json`; the combined Markdown report also embeds
the graph.

The map exposes evidence and structured decision summaries, not private step-by-step reasoning.
Passage IDs refer to retrieval chunks, not PDF page numbers, and model evidence labels/scores are
not calibrated confidence or proof. Check the cited passages in the paper before relying on them.

The underlying commands can also be run directly after configuration:

```bash
bash experiments/hpc/setup.sh
bash experiments/hpc/check.sh
PAPER=/absolute/path/to/paper.pdf MODEL_KEY=qwen2.5-32b-ollama \
  bash experiments/hpc/submit_paper.sh
```

`MODEL_KEY` may be `qwen2.5-32b-ollama`, `deepseek-r1-32b-dgx`, `gpt-oss-20b-ollama`,
`gpt-oss-120b-ollama`, `gemma4-31b-ollama`, or `gemma4-26b-ollama`.
Set `SUPP=/absolute/path/to/supplement.pdf` to include a supplementary PDF.

### A100 multi-GPU models

The current Ollama tags are `gpt-oss:120b` and `gemma4:31b`; `gemma-4-31B-it` is not the
Ollama tag. Ollama uses all GPUs visible to the server when a model cannot fit on one GPU, so
allocate the GPUs on one node and do not start one Ollama server per GPU. The submit helper
defaults to **2 GPUs for `gpt-oss:120b`** and **1 GPU for `gemma4:31b`/`gemma4:26b`**.
Override with `ONKO_NGPUS=4` or the scheduler-specific `ONKO_PBS_NGPUS`/
`ONKO_SLURM_GPU_REQUEST` variables.

On Randi:

```bash
ONKO_HPC_SITE=randi ONKO_NGPUS=2 \
  PAPER=/absolute/path/to/paper.pdf MODEL_KEY=gpt-oss-120b-ollama \
  bash experiments/hpc/submit_paper.sh
```

On Polaris:

```bash
ONKO_HPC_SITE=polaris ONKO_PBS_NGPUS=2 \
  PAPER=/absolute/path/to/paper.pdf MODEL_KEY=gpt-oss-120b-ollama \
  bash experiments/hpc/submit_paper.sh
```

For Gemma 4:

```bash
PAPER=/absolute/path/to/paper.pdf MODEL_KEY=gemma4-31b-ollama \
  bash experiments/hpc/submit_paper.sh
```

Set the model download list before first-use setup; weights are downloaded once to the
persistent `OLLAMA_MODELS` directory:

```bash
export ONKO_OLLAMA_MODEL_TAGS="gpt-oss:120b gemma4:31b"
bash experiments/hpc/setup_ollama.sh
```

Use one request at a time for the 120B model (`OLLAMA_NUM_PARALLEL=1`). If it does not fit
with the requested context, lower `ONKO_LOOP_NUM_CTX` or request 4 GPUs. All GPUs must be on the
same node; tensor-parallel vLLM is the alternative when Ollama cannot place the model reliably.

### Optional biomedical dense retrieval

The default retriever is dependency-light BM25 plus the configured LLM embedding endpoint. For
local biomedical dense retrieval, install the optional extra in the shared environment:

```bash
pip install -e "$ONKOLOOP/generator[retrieval]"
export SENTENCE_TRANSFORMERS_HOME="$ONKO_HPC_ROOT/models/sentence-transformers"
```

Set `retrieval.embedding_model` in a JSON config to a staged sentence-transformers checkpoint.
For MedCPT, use `ncbi/MedCPT-Article-Encoder` for documents and
`ncbi/MedCPT-Query-Encoder` for `retrieval.embedding_query_model`. The first explicit model
load downloads weights if they are not already cached; stage them during setup rather than from
inside a batch job. Retrieval uses reciprocal-rank fusion, keeps BM25 exact-term behavior, and
records the lexical/dense scores and model name in each evidence item. A missing optional
encoder falls back to BM25; retrieval similarity is never treated as scientific support.

## Interpretation boundary

This workflow accepts cancer-related papers generally; it does not select or download a study
cohort. Europe PMC records and knowledge-graph associations provide literature or biological
context, not statistical validation. Passing the software or comparison gate does not establish
that a generated hypothesis is scientifically true. Review source passages and evidence, and
validate proposed claims with independent data and domain experts.

The Argo/Polaris benchmark infrastructure remains separate under `experiments/argo2026/`,
`experiments/polaris2026/`, and `experiments/polaris/`; this guided workflow does not modify or
replace those benchmark jobs.

The development environment has no access to Polaris or Randi. Scheduler submission, cluster
modules, quotas, model loading, and live GPU execution must be verified on the target cluster.
