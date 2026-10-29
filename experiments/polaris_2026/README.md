# Polaris 2026: local open-weight model benchmark (Ollama)

Runs OnKoLoop against local open-weight models (Qwen, DeepSeek, GPT-OSS) on a Polaris GPU
node, so the results can be compared against the frontier-model benchmark in
`experiments/argo_2026/`.

## What you need to fill in

Only one thing: the path to the paper you want analyzed. Everywhere below, replace
`/path/to/paper.pdf` with that path (or `export PAPER=/path/to/paper.pdf` once and reuse it).

If you want to change *which models* get benchmarked, edit `models.tsv` in this directory.
Otherwise leave it alone, it already lists the three models this benchmark covers.

## One-time setup

Run these once. Safe to re-run any time, they skip work already done:

```bash
bash experiments/polaris/setup_env.sh      # sets up the shared Python environment
bash experiments/polaris/setup_ollama.sh   # downloads the models (Qwen, DeepSeek, GPT-OSS)
```

If a run later complains it can't find its knowledge-graph data, run:
```bash
bash experiments/polaris/rebuild_kg.sh
```

## Run it

**Try one model first** (fast way to check everything works):
```bash
PAPER=/path/to/paper.pdf bash experiments/polaris_2026/run_one_model.sh qwen2.5:32b
```

**Then run the full benchmark** (all three models):
```bash
export PAPER=/path/to/paper.pdf
bash experiments/polaris_2026/submit_sweep.sh
```

Both submit jobs to the GPU queue, they don't run immediately. Check on them with:
```bash
qstat -u $USER
```

## Check the results

Each run prints its own output folder path when submitted. Inside it, look for:
- `report.md` / `report.pdf`: the readable report
- `generator/hypotheses.json`: the underlying data

If those files exist and aren't empty, the run succeeded.
