# OnKoLoop notebooks

These tutorials are included in the `onkoloop` wheel under package resources.
From an installed package, list or export them with:

```python
from onkoloop import export_resources, list_resources

print(list_resources("notebooks"))
export_resources("onkoloop-tutorials", kind="notebooks")
```

| Notebook | What it covers |
|---|---|
| [01 quickstart](01_quickstart.ipynb) | Public Python API, offline mock, configurable expert team, connection checks for local Ollama, Gemini, NVIDIA NIM and OpenRouter |
| [02 P-Bench](02_pbench_validation.ipynb) | Oncology task loading, a prespecified exact test, evaluator and benchmark limits |
| [03 human review](03_human_validation.ipynb) | Human metrics, pairwise ratings, Bradley-Terry model |
| [04 NVIDIA NIM](04_nvidia_nim_remote.ipynb) | Hosted NIM calls from a local machine with no local GPU |
| [05 Polaris](05_polaris_alcf.ipynb) | ALCF Polaris PBS Pro CPU job for hosted NIM |
| [06 UChicago Randi/CRI](06_uchicago_randi_cri.ipynb) | Running on Randi with Slurm: which GPU partitions to use, time limits, network access, and the packaged templates |
| [07 IDO1 case study](07_ido1_case_study.ipynb) | Cancer-biology workflow, data leads, validation limits, and the multi-model IDO1 comparison used in the manuscript |

## Manuscript experiments

The benchmark and IDO1 study in the manuscript (SciFact, BioDSA-1K, top-model selection, IDO1
hypotheses scored by a separate fixed judge) run from `experiments/manuscript2026/`, not from these
notebooks. Start with its `README.md`; `RUNBOOK_IDO1.md` lists the commands step by step.

## Human expert opinion files

In [03 human review](03_human_validation.ipynb), replace the sample hypotheses with
the machine-generated IDs and statements, then run the template cell. It creates
`outputs/human_review/hypothesis_ratings.csv` and
`outputs/human_review/pairwise_comparisons.csv` relative to the notebook kernel's
working directory. The human expert fills in both files; the latter records pairwise
choices and is the input to the notebook's Bradley-Terry analysis. The repository
[CSV templates and scoring guide](../docs/human-review/README.md) are available for
manual use. The notebook-generated sheets are recommended because they include the
actual hypothesis IDs and complete pair schedule.

Hosted-model calls send prompts to the configured provider and may incur costs.
Never put credentials in notebooks, source control, or reports. `internet=False`
disables public literature lookups; it does not make hosted inference local.

The current PyPI distribution contains the generator API, benchmark adapter,
human-review tools, and packaged tutorials. The repository's downstream
`bioexec` provisioning/execution pipeline remains a separate source-checkout
component; the IDO1 notebook states this distinction explicitly.
