# Argo model benchmark

Runs hosted models through an existing `argo-proxy` endpoint; no GPU is needed.
Start the proxy and SSH tunnel according to your cluster setup, then run from the repository root:

```bash
export ARGO_BASE_URL=http://localhost:<port>/v1
bash experiments/argo2026/check_argo.sh
export PAPER=/path/to/paper.pdf
export ONKO_LOOP_JUDGE_MODEL=openai/<judge-model-id>
bash experiments/argo2026/run_one_model.sh <argo-model-id>
bash experiments/argo2026/run_sweep.sh
```

Use identifiers returned by `check_argo.sh`; edit `models.tsv` for the sweep.
Keep the judge fixed across every model and baseline. Set `ARGO_API_KEY` if your endpoint
requires it. `ARGO_CONCURRENCY` controls parallel runs; `RUN_ROOT` overrides the output folder.

Runs write status records, resolved configurations, reports, and hypothesis JSON.
Aggregate a completed sweep:

```bash
python3 experiments/argo2026/compare_argo_models.py \
  --root /path/to/run_root --out-dir outputs/argo_comparison
```

The comparator rejects mixed or missing judge identities. Review execution failures and
evidence coverage alongside subjective scores.
