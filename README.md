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
| Validate by lookup | Deterministic code queries public databases and applies fixed verdict rules (`steps/lib/lookup_validator.py`) | Strongest evidence in the pipeline. The LLM never writes the analysis. |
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

## Validate hypotheses against databases

Turn each hypothesis into one or more lookups.

```bash
python steps/lib/lookup_validator.py --self-test        # offline check, no network
python steps/lib/lookup_validator.py --live --call <function> '<json args>'
```

Every result has a `verdict`, a `reason`, the `source`, the raw `values` and a timestamp. Responses are cached on disk, so repeats are fast and reproducible.

| Question | Function | Example args |
|---|---|---|
| Is this variant pathogenic? | `clinvar_significance`, `dbsnp_clinical`, `variant_evidence` | `--live --variant rs80357906 --expected pathogenic` |
| Is the variant rare? | `variant_frequency` (gnomAD) | see docstring |
| Is the gene loss-of-function constrained? | `gene_constraint` (gnomAD LOEUF) | `{"gene":"TP53"}` |
| Is the gene expressed in a tissue? | `tissue_expression` (GTEx), `hpa_tissue_expression` (HPA) | `{"gene":"IGF1","tissue":"Liver","expected":"high"}` |
| Does a variant alter expression (eQTL)? | `gtex_eqtl`, `gtex_variant_id` | `{"gene":"IGF1","tissue":"Liver"}` |
| Does a gene alteration track with survival? | `outcome_association` (cBioPortal, log-rank) | `--live --gene TP53 --study brca_tcga --direction worse` |
| How often is a gene altered in a cohort? | `alteration_frequency` (cBioPortal) | see docstring |
| Is a gene prognostic in a cancer? | `hpa_cancer_prognostic` | see docstring |
| Is the gene linked to a disease? | `open_targets_association`, `protein_disease_link` | see docstring |
| Is it a drug target, or is there clinical evidence? | `drug_gene_interactions` (DGIdb), `civic_variants` | `{"gene":"EGFR"}` |
| Protein function, domains, location | `uniprot_info`, `protein_function` | `{"gene":"TP53"}` |
| Gene coordinates and annotation | `ensembl_gene`, `ucsc_gene_locus`, `ucsc_region_features` | `{"gene":"BRCA1"}` |
| What do all UCSC tracks say about this locus? | `ucsc_locus_all_tracks` | `{"gene":"BRCA1","include":["clinvar","gnomad"],"max_tracks":20}` |
| Is the gene in functional gene sets or terms? | `harmonizome_gene_term` | `{"symbol":"BRCA1","term":"breast"}` |
| Does a public dataset exist to test this? | `geo_datasets` (discovery only; metadata, never a verdict) | `{"query":"ovarian cancer expression"}` |
| Normalise a gene name | `resolve_gene` | see docstring |

Parameters differ by function; the docstrings in `steps/lib/lookup_validator.py` list them.

**Verdicts.** `SUPPORTED`: the database agrees under the fixed rule. `REFUTED`: queried successfully and disagrees (only some lookups can say this). `UNCERTAIN`: no match or below threshold, not a refutation. `NOT_TESTABLE`: the lookup failed or the response had an unexpected shape, never evidence.

Thresholds were fixed in advance: p < 0.05 with at least 10 patients per group; GTEx/HPA "high" is at least 10 TPM and "low" is under 1; Open Targets score at least 0.3; LOEUF under 0.6; "rare" is allele frequency under 1e-4. Decide thresholds before looking at results and report any change.

Worked example, for "BRCA1 loss is pathogenic in breast cancer and the gene is expressed in breast tissue":

```bash
python steps/lib/lookup_validator.py --live --variant rs80357906 --expected pathogenic
python steps/lib/lookup_validator.py --live --call tissue_expression '{"gene":"BRCA1","tissue":"Breast - Mammary Tissue","expected":"high"}'
python steps/lib/lookup_validator.py --live --call harmonizome_gene_term '{"symbol":"BRCA1","term":"breast"}'
```

Independent `SUPPORTED` results from different databases are worth far more than one.

## Write it up honestly

- Report the lookup, source, retrieval date and verdict for every claim.
- Keep `NOT_TESTABLE` and `UNCERTAIN` results in the write-up.
- Do not cite scores from executor-generated analyses unless you read the code and confirmed it used real data.
- Cite data sources and check licences. Harmonizome is CC-BY-NC-SA-4.0. OncoKB and COSMIC need licences or tokens and are not used by default.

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
setup.sh, run_onkoloop.sh   install, and run one paper (config.local.sh holds saved locations)
steps/        THE 2026 STUDY, one folder per step (start here: steps/README.md)
generator/    paper -> claims -> hypotheses (Python package onko_loop)
pipeline/     requirements, provider, executor, reporting (biomedical_executor); models.yaml = model registry
nextflow/     optional workflow-managed differential-expression pipeline
ui/           standalone study-brief and hypothesis-review app (see ui/README.md)
experiments/  setup scripts, Argo/Polaris helpers, older runs
manuscript/   papers, validation_pairs/ (staged flawed/comparator PDFs)
outputs/      all run outputs (git-ignored)
```

## Reproduce the 2026 study (cluster)

One-time setup:

```bash
cd <your OnKoLoop checkout> && git pull
JAVA_MODULE=openjdk bash experiments/setup.sh               # Nextflow, Harmonizome index (idempotent; Nextflow needs Java 17+)
# models (each tag must show in `ollama list`):
for m in nemotron-3-nano:4b nemotron-3-nano:30b qwen2.5:32b deepseek-r1:32b devstral:24b \
         nemotron-cascade-2:latest nomic-embed-text; do ollama pull $m; done
for m in gpt-oss:120b llama3.3:70b qwen2.5:72b deepseek-r1:70b nemotron-3-super:120b; do ollama pull $m; done  # multi-GPU arm
```

Optional offline sanity checks (no GPU, no models):

```bash
python steps/step6_figures/make_manuscript_figures.py --self-test
python steps/step4_plain_llm_baseline/plain_llm_baseline.py --self-test
python steps/step5_public_benchmarks/scifact_eval.py --self-test
```

Stage and inspect the flawed / comparator pairs (copies the main-text PDFs; edit nothing by hand):

```bash
python steps/step0_setup/stage_pairs.py --src manuscript/validation_pairs/source --out-dir manuscript/validation_pairs
cat manuscript/validation_pairs/pairs.tsv        # 10 neutral names: P01A.pdf ... P05B.pdf (already staged in the repo)
```

Submit everything:

```bash
bash steps/submit_all.sh                          # steps 0-6, base + multi-GPU Ollama models
INCLUDE_LARGE=0 bash steps/submit_all.sh          # skip the multi-GPU models
SKIP="4 5" bash steps/submit_all.sh               # skip steps (e.g. baseline and SciFact)
REPEATS_PAIRS=3 REPEATS_GWAS=3 bash steps/submit_all.sh
LARGE_GPUS=4 LARGE_MEM=256G bash steps/submit_all.sh   # match your multi-GPU nodes
```

Frontier models (Argo), on the login node with the tunnel open (`experiments/argo2026/README.md`):

```bash
export ARGO_BASE_URL=http://localhost:<port>/v1
bash experiments/argo2026/check_argo.sh                   # fill experiments/argo2026/models.tsv with real ids
SUBMIT_ARGO=1 bash steps/submit_all.sh
```

Monitor and collect:

```bash
squeue -u $USER                                   # jobs; logs in /scratch/suranap/logs/onko_*
ls outputs/onkoloop2026/                          # newest BENCHMARK_ID = results
sbatch --export=ALL,BENCHMARK_ID=<id> steps/step6_figures/run.sh    # re-run tables + figures any time
```

Optional: `bash steps/step5_public_benchmarks/clinvar.sh` (ClinVar known-answer check).
Human validation (Fig 4): fill `manuscript_figures/fig4/human_validation_template.csv`, save as
`human_validation_ratings.csv` in the same folder, re-run step 6.

## What you get

| Step | Question | Result |
|---|---|---|
| 1 | Which claims does it extract from each paper? | `step1_claims/*.json` |
| 2 | Is the flawed paper of each pair scored lower than its comparator? | `comparison/pairs_summary.md` |
| 3 | How do models compare on GWASMeta? | `comparison/gwasmeta_model_summary.csv` |
| 4 | Does it beat just asking the same model? | `comparison/baseline_summary.md` |
| 5 | Does evidence labelling hold up on SciFact? | `step5_public_benchmarks/scifact/` |
| 6 | Manuscript figures (every sub-panel its own file) | `manuscript_figures/` |

Details, folder map, and limits: [`steps/README.md`](steps/README.md).

## Other ways to run

- **Single paper, quick:** `bash run_onkoloop.sh --quick --paper path/to/paper.pdf` (see Quick start above).
- **One paper + public data on a GPU node:** `sbatch experiments/run.sh` (set `PAPER=` or `BUNDLE=`).
- **UI:** `cd ui && bun install --frozen-lockfile && bun run dev` → http://127.0.0.1:4173 (planning/review only).
- **TCGA-LUAD example:** verified UCSC Xena STAR matrix + GDC metadata → ClawBio PyDESeq2 → local MSigDB pathways →
  Europe PMC context → annotated report (see `nextflow/README.md`).

## Notes

- Set `ONKOLOOP` to this directory on RCC. the conda env (`$TOOLS/envs/onkoloop`, activated via `CONDA_SH`/`ONKO_ENV` in `steps/common.sh`) and `onkoloop_tools/data/` are external
  paths that keep their old names.
- SLURM jobs use `--no-requeue` (unseeded generation is not resumable) and a private Ollama port per job.
- The public-data resolver has a GWAS Catalog adapter only; other study designs exit as unsupported rather than
  substituting unrelated data.
