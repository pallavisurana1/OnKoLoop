# Argo 2026: frontier-model benchmark via Argo Gateway

Runs OnKoLoop against frontier models (Claude, GPT, etc.) through Argonne's Argo Gateway, so
the results can be compared against the local-model benchmark in `experiments/polaris_2026/`.
These are network calls, not GPU jobs. Everything here runs on a Polaris login node.

## What you need to fill in

- **A port number**, chosen when you set up `argo-proxy` (step 1 below). It shows up twice:
  opening the tunnel, and in `ARGO_BASE_URL`.
- **The paper you want analyzed**: replace `/path/to/paper.pdf` below with its path.
- **Which models to benchmark**: already listed in `models.tsv` (GPT-5, Claude Opus 5).
  Edit that file to add/remove models; get real model names from step 2 below, never guess one.

## 1. One-time: set up the tunnel to Argo

`argo-proxy` (Argonne's relay to the frontier models) runs on a separate machine, not on
Polaris, so you reach it through an SSH tunnel.

```bash
# on the CELS homes node, one-time install:
ssh -J schunduru@logins.cels.anl.gov schunduru@homes-01.cels.anl.gov
python3 -m venv argo-env && source argo-env/bin/activate && pip install argo-proxy
argo-proxy config init   # note the port number it prints
deactivate

# keep it running:
screen
source argo-env/bin/activate && argo-proxy serve
# press Ctrl+a then d to detach (leaves it running)
```

Then, from the Polaris login node you're actually working on, open the tunnel:
```bash
ssh -4 -N -f -L <port>:localhost:<port> -J schunduru@logins.cels.anl.gov schunduru@homes-01.cels.anl.gov
```

## 2. See which models are available

```bash
export ARGO_BASE_URL=http://localhost:<port>/v1
bash experiments/argo_2026/check_argo.sh
```
This prints the real, current list of model ids. Use these exact ids in `models.tsv`, don't
guess a name.

## 3. Run it

```bash
export ARGO_BASE_URL=http://localhost:<port>/v1
```

**Try one model first:**
```bash
PAPER=/path/to/paper.pdf bash experiments/argo_2026/run_one_model.sh argo:gpt-5
```

**Then run the full benchmark** (every model in `models.tsv`):
```bash
export PAPER=/path/to/paper.pdf
bash experiments/argo_2026/run_sweep.sh
```
This runs in the foreground. Put it in a `screen`/`tmux` session if you want it to survive
a disconnect.

## Check the results

Each run prints its own output folder path. Inside it, look for:
- `report.md` / `report.pdf`: the readable report
- `generator/hypotheses.json`: the underlying data

If those files exist and aren't empty, the run succeeded.

## Compare against the local-model benchmark

Once both this benchmark and `experiments/polaris_2026/` have completed runs:
```bash
python3 experiments/argo_2026/compare_argo_models.py \
  --root outputs/argo2026/<benchmark-id> \
  --out-dir outputs/argo2026/<benchmark-id>/comparison \
  --compare-with-root outputs/polaris2026/<polaris-benchmark-id>
```
(`<benchmark-id>` is printed when you ran `run_sweep.sh`; find `<polaris-benchmark-id>` the
same way under `outputs/polaris2026/`.)
