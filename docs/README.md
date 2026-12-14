# OnKoLoop documentation and project map

Start here to find the right files without guessing where they live. The Markdown
engine kit is maintained in `docs/engine/`; matching copies are bundled under
`generator/onkoloop/resources/engine/` so installed packages can export the guides
for a Claude, ChatGPT, Antigravity, or other LLM project workspace.

## Use the Markdown engine kit with another LLM

The numbered guides form a sequential workflow:

1. [00 — Start here](engine/00-start-here.md)
2. [01 — Workflow contract](engine/01-workflow-contract.md)
3. [02 — Hypothesis generation](engine/02-hypothesis-generation.md)
4. [03 — Data and validation](engine/03-data-and-validation.md)
5. [04 — Human review](engine/04-human-review.md)
6. [05 — Reporting and reproducibility](engine/05-reporting-and-reproducibility.md)

To export the Markdown files from an installed package:

```python
from onkoloop import export_resources

export_resources("onkoloop-project/onkoloop-engine", kind="engine")
```

Give the project the complete exported `engine/` folder, the relevant source
paper, and only data the project is authorized to use. Start with `00-start-here.md`.
The kit guides an LLM through source-claim extraction, competing hypotheses,
prespecified data analysis, human review, and cautious reporting; it does not
replace the Python package, statistical execution, or domain experts.

## Human expert input and Bradley-Terry

Open [notebook 03: Human validation](../notebooks/03_human_validation.ipynb) and
replace its example hypotheses with the machine-generated hypotheses. Running its
template cell creates these files under `outputs/human_review/` relative to the
notebook's current working directory:

- `hypothesis_ratings.csv` — expert scores (1–5) for biological plausibility,
  novelty, testability, evidence strength, clinical relevance, and overall priority.
- `pairwise_comparisons.csv` — expert-selected winner (or `tie`) for each hypothesis
  pair, plus reviewer confidence and rationale.

For sheets to download and fill manually, use the
[human review CSV templates and scoring guide](human-review/README.md). The notebook
generates run-specific sheets with the actual hypothesis IDs and all unique pairs,
which is recommended when reviewing more than two hypotheses.

Experts fill in the blank human fields; machine scores are not copied into these
templates. After the comparisons are complete, the notebook fits Bradley-Terry
strengths and an equal-strength likelihood-ratio test. This models the submitted
human preferences; it does not establish biological truth. For a Python API example,
see [the generator guide](../generator/README.md#human-review-and-bradley-terry).

## Repository map

| Location | Purpose |
|---|---|
| `generator/onkoloop/` | Canonical Python package implementation and its bundled resources |
| `docs/engine/` | Canonical numbered Markdown engine kit for other LLM project workspaces |
| `generator/onkoloop/resources/` | Packaged copies of engine guides, notebooks, and cluster resources for wheel export |
| `notebooks/` | Canonical notebook sources and human-readable tutorial index |
| `examples/cluster/` | Cluster setup and scheduler examples |
| `pipeline/biomedical_executor/` | Repository pipeline for data provisioning and analysis |
| `experiments/` | Experiment-specific configs, jobs, and outputs |
| `outputs/` | Local run artifacts, including generated human-review CSVs |

Use the [repository README](../README.md) for setup and the
[notebook index](../notebooks/README.md) for runnable tutorials.
