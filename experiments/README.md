# Testing OnKoLoop's frontier-vs-local model benchmark on Polaris

For a fresh local-model deployment on either ALCF Polaris or UChicago Randi—including
first-use environment/model/data setup and a readiness check before each run—see
[`hpc/README.md`](hpc/README.md).

Guide to running OnKoLoop's model benchmark on Polaris: frontier models (Claude, GPT, etc.
via Argonne's Argo Gateway) vs. local open-weight models (Qwen, DeepSeek, GPT-OSS via
Ollama). For design rationale, see `argo_2026/README.md` and `polaris_2026/README.md`.
The separately executed Open-Co-Scientist comparator protocol is in
`open_coscientist/README.md`.

## The shape of it

- **`argo2026/`**: frontier models via Argo. Runs on a Polaris **login node**, no GPU
  needed. It's just a network call through a relay called `argo-proxy`.
- **`polaris2026/`**: local open-weight models via Ollama. Needs a GPU, so it runs as a
  **PBS job**.
- **`polaris/`**: one-time shared setup both depend on (Python env, Ollama + weights).
- Both benchmarks analyze the **same paper** and write comparable artifacts (`report.md`,
  `report.pdf`, `generator/hypotheses.json`), compared via `argo2026/compare_argo_models.py`.

Shared infra lives under `/lus/grand/projects/GeomicVar/onkoloop_tools/` and
`/lus/grand/projects/GeomicVar/envs/onkoloop/`, already set up. Most of what follows is
"use what's already there," not "build it from scratch."

## 0. One-time setup (already done; skip unless something's missing)

```bash
bash experiments/polaris/setup_env.sh      # shared conda env at .../envs/onkoloop
bash experiments/polaris/setup_ollama.sh   # ollama + qwen2.5:32b, deepseek-r1:32b, gpt-oss:20b
```
Both idempotent, safe to re-run to pull another model or repair the env.

Also staged: an OptimusKG subset at
`/lus/grand/projects/GeomicVar/onkoloop_tools/kg_subsets/{requirements,executor,summarizer}`,
required for `--mode paper` regardless of backend. Rebuild with `experiments/polaris/rebuild_kg.sh`.

Activate the shared env before running anything by hand:
```bash
module use /soft/modulefiles && module load conda
conda activate /lus/grand/projects/GeomicVar/envs/onkoloop
export PYTHONPATH="$PWD/pipeline:$PWD/generator"
```

## 1. Set up the Argo tunnel (frontier-model testing only)

`argo-proxy` runs on a CELS "homes" node, reached via an SSH tunnel from whichever Polaris
login node you're on.

```bash
# one-time, on the CELS homes node:
ssh -J <you>@logins.cels.anl.gov <you>@homes-01.cels.anl.gov
python3 -m venv argo-env && source argo-env/bin/activate && pip install argo-proxy
argo-proxy config init   # note the port it reports
deactivate

# keep it running (screen session on the homes node):
screen
source argo-env/bin/activate && argo-proxy serve
# Ctrl+a d to detach

# from the Polaris login node you're on:
ssh -4 -N -f -L <port>:localhost:<port> -J <you>@logins.cels.anl.gov <you>@homes-01.cels.anl.gov
curl --noproxy '*' http://localhost:<port>/v1/models   # sanity check
```

The tunnel is tied to the specific login node you opened it on. Polaris load-balances SSH
across several, so check `hostname` if the tunnel seems unreachable and re-point it at
your current node if needed.

## 2. Quick validation: one model, one paper, before trusting a full sweep

**Frontier (Argo):**
```bash
export ARGO_BASE_URL=http://localhost:<port>/v1
PAPER=/path/to/any_paper.pdf bash experiments/argo_2026/run_one_model.sh <id-from-check_argo.sh>
```
Run `bash experiments/argo_2026/check_argo.sh` first to get a real model id. Don't guess one.

**Local (Ollama, PBS job):**
```bash
PAPER=/path/to/any_paper.pdf bash experiments/polaris_2026/run_one_model.sh gpt-oss:20b
```
`gpt-oss:20b` is the fastest of the three staged models. Track with `qstat -u $USER`.

**Either way**, confirm `report.md`, `report.pdf`, `report_detailed.md`, `report_detailed.pdf`,
and `generator/hypotheses.json` exist and are non-empty.

## 3. The full benchmark

```bash
# frontier models (populate experiments/argo_2026/models.tsv from check_argo.sh output first)
export PAPER=/path/to/paper.pdf
bash experiments/argo_2026/run_sweep.sh

# local models
export PAPER=/path/to/paper.pdf
bash experiments/polaris_2026/submit_sweep.sh
```

## 4. Comparing results

```bash
python3 experiments/argo_2026/compare_argo_models.py \
  --root outputs/argo2026/<benchmark-id> --out-dir outputs/argo2026/<benchmark-id>/comparison

python3 experiments/argo_2026/compare_argo_models.py \
  --root outputs/polaris2026/<benchmark-id> --models-tsv experiments/polaris_2026/models.tsv \
  --out-dir outputs/polaris2026/<benchmark-id>/comparison \
  --compare-with-root outputs/argo2026/<benchmark-id>
```
The local-model comparison reuses the `argo2026` script on purpose. See its docstring.
