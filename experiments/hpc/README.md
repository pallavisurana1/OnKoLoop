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

`MODEL_KEY` may be `qwen2.5-32b-ollama`, `deepseek-r1-32b-dgx`, or `gpt-oss-20b-ollama`.
Set `SUPP=/absolute/path/to/supplement.pdf` to include a supplementary PDF.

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
