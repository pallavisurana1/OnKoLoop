# Biomedical executor

Converts hypotheses into requirements, provisions data, selects or generates an analysis,
and writes interpreted results. See the [repository guide](../../README.md) for setup and runs.

- `coscientist/`: requirements, provisioning, analysis routing, interpretation, and reports.
- `loop/`: agent execution and verification.
- `tools/`: analysis tools, contracts, and registries.
- `data/`: knowledge-graph and data preparation.
- `eval/`: judge calibration and model evaluation.

The model registry is `pipeline/models.yaml`. Run commands from the repository root with
`PYTHONPATH=pipeline:generator`. Inspect generated analysis code and provenance before treating
an executed result as scientific evidence.
