# OnKoLoop generator

Extracts source claims, proposes competing hypotheses, attaches evidence, and scores cards.
Run commands below from the repository root. See [setup](../README.md).

## Install

The generator is the first Python distribution in this repository. After a release is
published, install it with:

```bash
python -m pip install "onkoloop[api]"
```

For development from a checkout, install the same package in editable mode:

```bash
python -m pip install -e "./generator[api]"
onkoloop run --paper path/to/paper.pdf --mode paper_only \
  --config generator/configs/default.json --out-dir outputs/generator_run
```

The `api` extra enables hosted models through LiteLLM; local Ollama and deterministic
mock runs do not require it. Import the Python API with `import onkoloop`:

```python
from onkoloop import get_agent_catalog, run_paper

catalog = get_agent_catalog()
team = [agent for agent in catalog if agent["name"] in {
    "Cancer Biologist", "Computational Biologist", "Critical Reviewer"
}]
artifacts = run_paper(
    "path/to/paper.pdf",
    out_dir="outputs/python_run",
    model_profile="dry_run",
    internet=False,
    config={"agent_selection": {"mode": "fixed"}, "agents": team},
)
```

`model_profile="dry_run"` is only for software checks. For research runs, choose a real
local or hosted model and review the generated evidence and reports. The `agent_catalog`
contains the default specialists; set `agent_selection.mode` to `auto` to have OnKoLoop
select experts from that catalog, or `fixed` and set `agents` to a hand-picked team.
See the [interactive notebooks](../notebooks/README.md) and
[cluster job examples](../examples/cluster/README.md). Randi/CRI users can follow
the [full Slurm workflow](../experiments/cri/README.md), including readiness,
GPU checks, and submission. Installed-package users can export the same tutorials
and engine guides with `export_resources()`.

Repeat `--paper`, `--paper-analysis`, or `--data` for multiple inputs. Modes:
`paper_only`, `data_only`, `paper_data`. Use `onkoloop run --help` for options.
Outputs include `hypotheses.json`, Markdown and PDF reports, provenance, and audit metrics.

### OpenRouter smoke test

Copy `generator/configs/openrouter.example.json` and select a model available in your
OpenRouter account. Set `OPENROUTER_API_KEY` in the environment (never in the config file), then
make one low-token model call:

```bash
export OPENROUTER_API_KEY="your-key"
onkoloop preflight --config generator/configs/openrouter.example.json --check-model
```

Hosted calls may incur charges and send their prompts to the provider. The example uses
OpenRouter's OpenAI-compatible endpoint; availability and pricing depend on the selected
model. `preflight --check-model` only sends a short readiness prompt. The example disables
public literature lookups, but hosted model requests still go to OpenRouter.

For NVIDIA NIM, use `generator/configs/nvidia_nim.example.json` and set
`NVIDIA_NIM_API_KEY` through your shell or approved secret store. The notebook contains
equivalent short calls to both services.

## Judge and retrieval

Set `judge.provider` (`ollama` or `litellm`) and `judge.model` independently of generator
models. The default `judge.model="auto"` selects a different installed Ollama completion model
(prefer `deepseek-r1:8b`, then `deepseek-r1:14b`). It chooses once per run and fails clearly if
no alternative is available. An explicit judge matching a generation model is rejected unless
`judge.allow_self_judging=true` is deliberately set. The resolved judge is recorded in outputs.
Environment overrides:
`ONKO_LOOP_JUDGE_PROVIDER`, `ONKO_LOOP_JUDGE_MODEL`. Compare runs using the same judge.
All six critic scores must be finite numbers in [0,1]. Scores are subjective, not verdicts.

Public API lookups are on by default: Europe PMC evidence, Semantic Scholar recommendations,
OpenAlex context, and Harmonizome fallback when local context is missing. Queries leave the machine.
No key is required; `S2_API_KEY` is optional. Related papers are context, not confirmation.
For offline generation, use `--no-internet` (or `internet=false` / `ONKO_LOOP_INTERNET=0`).
Individual services can be disabled with `pubmed.enabled=false`, `semantic_scholar.enabled=false`,
or `BIOEXEC_HARMONIZOME_ONLINE=0`. Mock runs remain offline. Optional `OPENALEX_API_KEY`
provides OpenAlex authentication. API availability, errors, and claim lookup statuses are recorded
in `run_meta.public_api_status`; failures are not evidence that no relevant papers exist.

## P-Bench statistical validation

The package exposes a loader and evaluator for the public [P-Bench dataset](https://huggingface.co/datasets/May2222/P-Bench):

```python
from scipy.stats import binomtest
from onkoloop import evaluate_pbench, load_pbench_task

task_id = "binomial_test/biodsa__sclc_clcgp__task_1"

def analyze(task):
    observed = int(task.data["tp53_mutated"].sum())
    return {"p_value": binomtest(observed, len(task.data), 0.05, alternative="greater").pvalue}

result = evaluate_pbench(analyze, task_ids=[task_id])
```

`load_pbench_task()` exposes the question and data only; the evaluator retrieves
the answer key after the predictor returns. The 425-task corpus is downloaded on
demand from pinned revision `402205d` and cached locally rather than copied into
the wheel. Decision accuracy and p-value error do not score method selection or
validate a biological hypothesis. P-Bench is CC BY 4.0; cite Fisher-R1 / P-Bench
(arXiv:2608.07437). See
[the detailed notebook](../notebooks/02_pbench_validation.ipynb).

## Human review and Bradley-Terry

Human reviewers can rate each generated hypothesis from 1–5 on biological
plausibility, novelty, testability, evidence strength, clinical relevance, and
overall priority. Pairwise comparisons can be analyzed with an optional
Bradley-Terry model:

```python
from onkoloop import create_human_review_template, fit_bradley_terry

files = create_human_review_template(hypotheses, "outputs/human_review")
# A human fills and saves pairwise_comparisons.csv before fitting:
preferences = fit_bradley_terry(files["comparisons_csv"], criterion="overall_priority")
```

Install `onkoloop[eval]` for SciPy. The Bradley-Terry likelihood-ratio test
measures relative human preference strength, not scientific truth or
inter-reviewer reliability. Preserve the completed forms and report disagreements.
The [human-review notebook](../notebooks/03_human_validation.ipynb) explains the
rating scale and complete workflow.

## Bundled tutorials and project instructions

The wheel includes notebooks, scheduler templates, and Markdown engine guides
for LLM-based project workspaces. Export them without overwriting existing files:

```python
from onkoloop import export_resources, list_resources

print(list_resources())
export_resources("onkoloop-project-kit")
```

NVIDIA NIM in the local-computer notebook is a hosted API, so the client machine
does not need a GPU; prompts leave the machine and may incur charges. Polaris
uses PBS Pro, and its template is a CPU job for hosted NIM. The supplied
[UChicago CAFCW experiment](https://github.com/pallavisurana1/OnKoLoop/tree/paper-hypothesis-pipeline/experiments/cafcw2026)
uses Slurm from an RCC login node: `tier1q` for hosted API inference and `gpuq`
with one GPU for local Ollama checks. Package templates reflect those examples;
confirm current queue/account access and site policy before use.

Rescore saved hypotheses without regenerating evidence; outputs retain original metrics
and record new averages under `rescore_metrics`:

```bash
PYTHONPATH=generator python3 -m onkoloop.rescore \
  --config generator/configs/fixed_judge.example.json \
  --out-dir outputs/rescored path/to/hypotheses.json
```

## Checks

```bash
PYTHONPATH=generator python3 -m unittest discover -s generator/onkoloop -t generator -p 'test_*.py'
PYTHONPATH=generator python3 -m onkoloop.benchmark --out-dir outputs/structural_benchmark
```

The mock benchmark checks software structure using synthetic responses, not scientific accuracy.
`configs/` contains profiles; `scripts/` contains extraction and submission-artifact helpers.
