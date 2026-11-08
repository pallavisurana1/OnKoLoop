# OnKoLoop

Local-first cancer research pipeline: paper/data → source claims → competing hypotheses →
analysis requirements → data provisioning → execution → reports.
Hypotheses, literature context, and review scores require scientific review.
Public API retrieval is enabled by default. Set `INTERNET=0` for an offline quick run,
or use the generator’s `--no-internet` option.

## Setup and run

```bash
bash setup.sh --check
bash setup.sh
bash run_onkoloop.sh --paper path/to/paper.pdf
bash run_onkoloop.sh --paper path/to/paper.pdf --data path/to/data.csv
# Generate hypotheses and submission artifacts without downstream execution:
bash run_onkoloop.sh --quick --paper path/to/paper.pdf
```

Use `--model <ollama-model>` to select a generator. Configure the fixed judge separately
in `judge.provider` and `judge.model`; keep it constant across compared runs.
Nextflow is optional: `bash setup.sh --with-nextflow` (requires Java 17+).
Local runs require the configured Ollama models. Setup locations can be overridden with
`TOOLS` and `CONDA_SH`. API models require provider credentials.

Full runs write reports and `generator/hypotheses.json` under `outputs/single_run/`.
Quick runs write extraction, hypotheses, and submission artifacts to a timestamped output folder.
Generated analyses need inspection: simulated data and model-generated scores are not validation.

## Components

- [Generator](generator/README.md): extraction, hypotheses, evidence, fixed judging, rescoring.
- [Pipeline](pipeline/biomedical_executor/README.md): provisioning, analysis, interpretation.
- [Experiments](experiments/README.md): setup stages and Argo/Polaris benchmarks.
- [UI](ui/README.md): study planning and result review.

`manuscript/` holds paper drafts; `inputs/` and `outputs/` hold local research artifacts.
