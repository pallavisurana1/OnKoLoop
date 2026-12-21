# Experiments

Benchmark helpers use the same paper across model runs. Run commands from the repository root.

- [Argo](argo2026/README.md): hosted models through an Argo proxy, on a login node.
- [Polaris](polaris2026/README.md): local Ollama models submitted as PBS GPU jobs.
- [UChicago Randi/CRI](cri/README.md): full Slurm workflow, GPU availability checks, and automatic partition selection.
- `polaris/`: shared environment, Ollama installation, and knowledge-graph setup.
- `setup_stages/`: individual Nextflow, nf-core, Harmonizome, and public-data setup scripts.

```bash
bash experiments/polaris/setup_env.sh
bash experiments/polaris/setup_ollama.sh
# Harmonizome and public datasets:
bash experiments/setup.sh
```

Nextflow/nf-core are skipped by default. Install with `SETUP_NEXTFLOW=1 bash experiments/setup.sh`
(requires Java 17+), or `bash setup.sh --with-nextflow`. For external pipeline checkouts, set
`ONKOLOOP_PIPELINES` and use `PYTHONPATH=pipeline python3 -m biomedical_executor.coscientist.nf_pipelines --help`.

Select models in each benchmark's `models.tsv`. Use the same `judge.provider` and
`judge.model` for comparisons; retain generator configurations, status records, and outputs.
Inspect run status and analysis results, not only whether report files exist.
