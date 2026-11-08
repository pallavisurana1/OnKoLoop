# Polaris local model benchmark

Submits Ollama model runs as PBS GPU jobs. Run from the repository root after setting up
`experiments/polaris/setup_env.sh` and `experiments/polaris/setup_ollama.sh`.

```bash
PAPER=/path/to/paper.pdf bash experiments/polaris2026/run_one_model.sh qwen2.5:32b
export PAPER=/path/to/paper.pdf
bash experiments/polaris2026/submit_sweep.sh
qstat -u "$USER"
```

Edit `models.tsv` to select models. Configure the same fixed judge for all compared runs.
Jobs print output locations; inspect job status, reports, and `generator/hypotheses.json`.
If knowledge-graph resources are missing, run `experiments/polaris/rebuild_kg.sh`.
