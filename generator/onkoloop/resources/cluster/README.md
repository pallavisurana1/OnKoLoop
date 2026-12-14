# Cluster templates

These are starting points, not allocations. Confirm current account, queue,
scheduler, modules, filesystem, outbound-network, and secret-management rules
with your site documentation before submitting work.

## ALCF Polaris

Polaris uses PBS Pro. It has GPUs, but an OnKoLoop job that calls NVIDIA NIM's
hosted API needs only CPU resources because inference runs at NVIDIA's endpoint.
This is not an on-node NIM deployment. If you run model weights on Polaris,
request the appropriate GPU resources and follow ALCF's current model-serving
guidance.

```bash
qsub -v PAPER=/path/paper.pdf,OUT_DIR=/path/results,ONKOLOOP_CONFIG=/path/config.json \
  onkoloop_polaris.pbs
```

Follow current [ALCF Polaris documentation](https://docs.alcf.anl.gov/polaris/).
Use your approved credential mechanism; never place an API secret in the job
script, notebook, JSON config, or command line.

## UChicago RCC / Randi / CRI

The user's [CAFCW experiment scripts](https://github.com/pallavisurana1/OnKoLoop/tree/paper-hypothesis-pipeline/experiments/cafcw2026)
submit from a UChicago RCC login node with Slurm. They use `tier1q` for a hosted API run and
`gpuq` plus one GPU for local Ollama checks. This package includes a CPU/API
template and a local-GPU template based on those patterns. Queue names,
accounts, paths, and allocation limits are user- and project-specific; verify
them with current RCC guidance before submitting. `randi-uchicago.md` records
the exact setup fields to confirm.
