# Running OnKoLoop on clusters

The job templates assume you have already installed `onkoloop[api]` in a Python
environment visible on compute nodes and placed your JSON config, input paper, and output
directory on a filesystem accessible to the job.

## Slurm

```bash
sbatch --export=ALL,PAPER=/shared/paper.pdf,OUT_DIR=/shared/results,ONKOLOOP_CONFIG=/shared/onkoloop.json,ONKOLOOP_VENV=/shared/venvs/onkoloop examples/cluster/onkoloop.slurm
```

## Polaris (PBS Pro)

Polaris uses PBS Pro rather than Slurm. Adjust account, queue, and resource directives to
your allocation and current site guidance:

```bash
qsub -v PAPER=/path/paper.pdf,OUT_DIR=/path/results,ONKOLOOP_CONFIG=/path/onkoloop.json,ONKOLOOP_VENV=/path/venvs/onkoloop examples/cluster/onkoloop_polaris.pbs
```

For an API-backed run, append the *name* of the key variable already present in your
submission environment, for example `,OPENROUTER_API_KEY` or `,NVIDIA_NIM_API_KEY`.
PBS passes its value without placing the secret itself in the command text.

Both templates call `onkoloop preflight` and then run a paper-only workflow with public
literature lookups disabled. They request CPU resources because OpenRouter and NVIDIA NIM
run inference remotely. For local models, adapt the resource request and model endpoint
to the cluster's local service.

Do not put API keys in job scripts, config files, source control, or command-line
arguments. Use the cluster's approved secret manager or environment export policy, and
confirm secrets are propagated to compute nodes before submitting a paid API call.
Model providers receive prompts and may charge for usage.
