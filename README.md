# OnKoLoop

A local-first, agentic framework for cancer research. Give it a paper, a paper plus data, or data plus a question. It
generates alternative hypotheses, decides what evidence could test them, runs a validated analysis when one fits the data
contract, and writes an annotated, reproducible report.

Scores it produces are model-generated audit metrics, **not** proof that a hypothesis is true. Citations and knowledge-graph
hits are context, never statistics or verdict evidence.

## How it works

```text
paper / paper + data / data + question
  1 Generator     claims ledger + specialist agents -> ranked "comparison cards" (competing hypotheses)
  2 Requirements  analysis contract: modality, comparison, controls, what counts as inconclusive
  3 Provider      local OptimusKG / Biomni lake / Harmonizome first; public retrieval is logged
  4 Executor      validated adapter first (hybrid), bounded agentic planner/coder otherwise
  5 Interpretation + report (Markdown/PDF), Europe PMC context, suggested follow-ups
```

## What to trust

| Stage | What happens | How far to trust it |
|---|---|---|
| Generate | An LLM reads the paper and writes ranked hypotheses: the paper's claim, alternative mechanisms, confounders, decisive tests | Proposals only. Check them. |
| Validate | The pipeline separates retrieved context, evidence labels, proposed tests, and audit scores | Proposals still require expert review; scores are not proof. |
| Validate by generated code | The executor's LLM writes and runs analysis code | Weak with small models. Observed: fabricated data (`np.random`), invented labels, accepted by the scorer. Treat these verdicts as invalid unless you have inspected the code. |

Scores are audit metrics, not proof that a hypothesis is true. A failed or unexpected lookup is `NOT_TESTABLE`. A missing match is `UNCERTAIN`, never `REFUTED`.

## Quick start: setup

Needs Linux (or an HPC login node) with internet, a GPU for the larger models, and conda.

```bash
git clone <repo> OnKoLoop && cd OnKoLoop
bash setup.sh --check              # see what is already installed
bash setup.sh                      # conda env, packages, Biomni tools, Harmonizome index (no bulk data)
bash setup.sh --with-models        # optional: install Ollama and pull the local models (large)
bash setup.sh --with-bulk-data     # optional: bulk copies of cBioPortal, ClinVar, dbSNP, GTEx, HPA (tens of GB)
```

Locations default to `$HOME/onkoloop_tools`; override with `TOOLS=<dir>` and `CONDA_SH=<path>`. Choices are saved to `config.local.sh`. Re-running is safe. Skip the bulk data unless you need offline or heavy use, because the lookups use APIs.

## Quick start: generate hypotheses from a paper

```bash
bash run_onkoloop.sh --paper my_paper.pdf                       # runs now with the default model
bash run_onkoloop.sh --paper my_paper.pdf --model qwen2.5:32b   # choose a pulled Ollama model
bash run_onkoloop.sh --paper my_paper.pdf --slurm               # submit as a 1-GPU SLURM job
bash run_onkoloop.sh --paper my_paper.pdf --data my_data.csv    # paper plus your own data
bash run_onkoloop.sh --paper my_paper.pdf --prompt-file my_prompt.txt
bash run_onkoloop.sh --quick --paper a.pdf [--paper b.pdf]      # fast: claims -> hypotheses -> journal tables/figures, no executor
```

Full runs write to `outputs/single_run/<timestamp>/`: `report.md` and `report.pdf` (readable report), `report_detailed.*` (audit trail) and `generator/hypotheses.json`. `--quick` writes `quick_<timestamp>/` with `onkoloop/hypotheses.json` and `journal_submission/`.

Read the hypotheses first. Each should name the competing explanation and the test that would separate them. Drop any you cannot state as a testable claim about a gene, variant, tissue, disease or drug.

## Evidence and limitations

The paper pipeline records claim provenance, retrieved context, evidence labels, validation
status, and model-generated audit scores in its output JSON and reports. These outputs are
structured research proposals, not biological truth or independent replication. Review the
source claims, cited evidence, proposed controls, and decisive tests before using a hypothesis.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `OnKoLoop env not found` | Run `bash setup.sh` |
| `Model ... not pulled` | `ollama pull <model>` or `bash setup.sh --with-models` |
| `NOT_TESTABLE: lookup failed` | Read the reason. Common causes: no internet on a compute node (use a login node), a rate limit (wait; results are cached), or an API response-shape change (report the printed output). |
| gnomAD rate-limit errors | About 10 requests per minute. Retry after a minute. |
| UCSC is slow | Limited to about 1 request per second. Lower `max_tracks` or use `include`. |
| `lifelines` missing in executor code | `pip install "lifelines>=0.28"` (already in `environment.yml`) |

## Known limits

- The lookup validator is standalone. The pipeline's executor does not call it yet, so run lookups yourself or script them.
- Only some live lookups have been confirmed against the real APIs. Report any `NOT_TESTABLE` with its printed output.
- The executor does not yet reject analysis code that uses simulated data.
- OncoKB, COSMIC and DepMap are not wired in (tokens, licences or downloads only).

## Repository layout

```text
setup.sh, run_onkoloop.sh  install and run the paper -> claims -> hypotheses pipeline
generator/    paper extraction, claim ledger, hypothesis generation, scoring, and figures
pipeline/     requirements, provider, executor, reporting (biomedical_executor); models.yaml = model registry
nextflow/     optional workflow-managed differential-expression pipeline
ui/           standalone study-brief and hypothesis-review app (see ui/README.md)
experiments/  setup scripts and Argo/Polaris model-comparison helpers
manuscript/   paper inputs and drafts
outputs/      all run outputs (git-ignored)
```

## Run the paper-to-hypothesis pipeline

One-time setup:

```bash
cd <your OnKoLoop checkout> && git pull
JAVA_MODULE=openjdk bash experiments/setup.sh
ollama pull qwen3:32b
```

Run one paper:

```bash
bash run_onkoloop.sh --quick --paper manuscript/OnKoLoop_V2.pdf --model qwen3:32b
```

Run paired papers:

```bash
bash run_onkoloop.sh --quick --paper manuscript/paper1.pdf --paper manuscript/paper2.pdf --model qwen3:32b
```

Run the retained local Polaris model sweep:

```bash
bash experiments/polaris2026/submit_sweep.sh
```

Run the retained Argo frontier comparison:

```bash
export ARGO_BASE_URL=http://localhost:<port>/v1
bash experiments/argo2026/check_argo.sh
bash experiments/argo2026/run_sweep.sh
```

## What you get

| Output | Purpose |
|---|---|---|
| Paper analysis | `outputs/paper_run_TIMESTAMP/paper_analysis.json` |
| Ranked hypotheses | `outputs/paper_run_TIMESTAMP/onkoloop/hypotheses.json` |
| Evidence and reports | `outputs/paper_run_TIMESTAMP/onkoloop/` |
| Journal tables and figures | `outputs/paper_run_TIMESTAMP/journal_submission/` |

## Other ways to run

- **Single paper:** `bash run_onkoloop.sh --quick --paper path/to/paper.pdf`.
- **UI:** `cd ui && bun install --frozen-lockfile && bun run dev` → http://127.0.0.1:4173 (planning/review only).
- **Nextflow:** use `nextflow/` for the optional workflow-managed differential-expression pipeline.

## Notes

- On RCC, keep the conda environment and Ollama model directory on scratch and pass their
  locations through `TOOLS`, `CONDA_SH`, and `ONKO_ENV`.
- SLURM jobs should use a private Ollama port per job; pass its endpoint to the extractor
  when launching distributed jobs.
