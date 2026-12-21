# OnKoLoop

OnKoLoop is a research assistant for exploring cancer biology. It analyzes
scientific papers and datasets, organizes findings into traceable claims, and
generates competing, testable hypotheses with supporting evidence and reports.
Its results are intended to help researchers plan and review work. Generated
hypotheses, evidence summaries, and model scores are proposals—not scientific
validation or a substitute for expert judgment.

## Graphical abstract

<!-- Add graphical.jpg to the repository root to display the graphical abstract here. -->
![OnKoLoop graphical abstract](graphical_abstract.pdf)

## How it works

An OnKoLoop run can:

1. Analyze a research paper, a dataset, or both.
2. Extract and organize claims and relevant evidence.
3. Generate alternative biological hypotheses and proposed ways to test them.
4. Score and report the results so researchers can inspect the supporting
   material, limitations, and provenance.

The command-line package is in `generator/`. The repository also includes
notebooks, cluster examples, evaluation tools, and an optional local study
planning and review interface.

## Quick start

You need Python 3.10 or later. From the repository root, install OnKoLoop and
the optional hosted-model and evaluation dependencies:

```bash
python -m pip install -e "./generator[api,eval]"
```

Run the generator on a paper PDF:

```bash
onkoloop run \
  --paper path/to/paper.pdf \
  --mode paper_only \
  --config generator/configs/default.json \
  --out-dir outputs/my-run
```

The run directory contains the generated hypotheses, reports, provenance, and
audit metrics. Use `onkoloop run --help` to see all input and mode options. For
example, a run can use a dataset as well as a paper, or work with a dataset
alone. Select and configure a model before a research run; the full setup and
configuration instructions are in the [generator guide](generator/README.md).

## Models, data, and responsible use

OnKoLoop can use local models or hosted model providers. Hosted model requests
send prompts to the selected provider and may incur charges. Literature lookups
also use public online services by default; use `--no-internet` to disable those
lookups when appropriate. Disabling literature lookups does not prevent a
hosted model provider from receiving prompts. Review provider terms and your
institution's data policies before sending research materials to an external
service.

Treat generated claims, hypotheses, evidence summaries, and scores as material
for human review. A score or a successful software run does not establish that
a biological hypothesis is true.

## Guides and examples

- [Generator guide](generator/README.md): installation, command-line and Python
  APIs, model configuration, outputs, and package features.
- [Notebooks](notebooks/README.md): quickstart, P-Bench validation, human review,
  hosted-model examples, cluster workflows, and an IDO1 case study.
- [Human review guide](docs/human-review/README.md): rating criteria,
  pairwise-comparison templates, and analysis guidance.
- [Workflow guides](docs/README.md): a set of documents describing hypothesis
  generation, data and validation, human review, and reporting.
- [Cluster examples](examples/cluster/README.md): example Slurm and Polaris PBS
  job files.
- [UChicago Randi/CRI workflow](experiments/cri/README.md): environment
  preparation, readiness checks, GPU selection, and Slurm submission.
- [`run_onkoloop.sh`](run_onkoloop.sh) and [`setup.sh`](setup.sh): scripts for
  setting up and running the repository's broader analysis workflow.

## Repository layout

- `generator/` — installable Python package and its command-line interface.
- `pipeline/` — components for the broader analysis workflow.
- `notebooks/`, `docs/`, and `examples/` — tutorials, guides, and job templates.
- `experiments/` and `validation/` — research workflows and evaluation tools.
- `ui/` — optional local study-planning and hypothesis-review app.
- `manuscript/` — manuscript files used by research workflows.

## Citation

Citation information will be added here when the project's publication details
are available.
