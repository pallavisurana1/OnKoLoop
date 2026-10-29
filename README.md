# OnKoLoop

OnKoLoop is a local-first, agentic framework for cancer research. It supports three entry
points: a paper alone, a paper plus data, or data plus a scientific question. It generates
alternative hypotheses from the paper; decides what evidence could test them; selects and runs a
validated analysis capability when one matches the data contract; and produces an annotated,
reproducible report.

It is not limited to differential expression. The planning layer is modality-agnostic: it can
specify contracts for expression, survival, clustering, enrichment, correlation, variants,
sequence, or other computational analyses. A specialised analysis is executed only when a
validated local adapter exists. Bulk RNA-seq differential expression is the current complete
ClawBio integration; unregistered analysis types use the bounded generic executor rather than
pretending that an unsuitable tool is valid.

## Standalone research UI

The optional [`ui/`](ui/README.md) app runs independently of OpenScience. Create
and share study briefs, then review OnKoLoop hypothesis cards, analysis contracts,
dataset suitability, and provenance in your browser.

```bash
cd ui
bun install --frozen-lockfile
bun run dev
```

Open **http://127.0.0.1:4173**. The example works without Python or a model backend.
For real work, export a study brief, run it in your existing OnKoLoop environment
with `python ui/run_study.py`, and load the resulting `hypotheses.json`. See the
[UI guide](ui/README.md) for the complete workflow, synthetic smoke test, and
storage boundaries. This preview supports planning and generator-result review;
it does not launch or monitor pipeline jobs from the browser.

## Architecture

```text
paper / paper + data / data + question
  → paper-grounded hypothesis generation
  → requirements and analysis-contract agent
  → local-resource provider
  → validated capability executor
  → biological interpretation, report, and proposed follow-ups
```

1. **Generator** — reads a paper locally, indexes it with hybrid retrieval, extracts a source-claim
   ledger (including substantive Discussion and limitation claims), and uses specialised mechanistic,
   translational, computational, and critical-review agents to generate comparison cards rather than
   free-floating hypotheses. Each card names the source claim, shared observation, null/confounder,
   discriminating prediction, decisive test, scope, and known-versus-speculative boundary.
   It also emits a typed analysis contract, a metadata-only dataset-suitability gate, a proposed
   replication plan, and a machine-readable graph linking claims, evidence, and planned tests.
2. **Requirements** — converts a hypothesis or question into an analysis contract: modality,
   comparison, inputs, controls, outputs, and what would count as an inconclusive result.
3. **Provider** — consults local resources first: OptimusKG for entity context, the verified
   Biomni lake for reference data and gene sets, and the optional versioned local Harmonizome
   index for gene–attribute concept priors. If public retrieval is enabled, it records the
   external query and provenance.
   For paper+public-data runs, the pre-run resolver extracts DOI/PMID from the PDF, identifies
   the study design, selects a compatible registry adapter, and caches bulk releases across
   sessions. It refuses unsupported modalities instead of substituting an unrelated cohort.
4. **Capability executor** — selects a local skill only after validating the input/output
   contract. For bulk RNA-seq, ClawBio `rnaseq-de` runs with PyDESeq2 and writes QC, PCA, MA,
   volcano, DE tables, and reproducibility files.
5. **Interpretation and report** — maps result identifiers through OptimusKG, Harmonizome, and Biomni
   `gene_info`, runs local Biomni MSigDB pathway analysis when the resource/schema is verified,
   then writes an annotated Markdown/PDF report.
6. **Literature context and follow-ups** — when explicitly enabled, the source-claim ledger sends a
   bounded Europe PMC query for every extracted substantive claim and records records-found,
   no-records-found, or unavailable status. This is broad claim coverage, not a claim of an exhaustive
   search of all literature. For public-data runs, a post-analysis agent also derives a concise query
   from completed result artifacts. Citations provide context only: they never change a p-value, FDR,
   method, or computed verdict. A second agent recommends relevant installed ClawBio skills; it does
   not execute them without explicit scientist confirmation.

## Evidence boundaries

- The executor uses the data and analysis contract, not a paper’s conclusion.
- OptimusKG, Harmonizome, and Biomni-lake information are clearly labeled as biological context or provenance;
  they are not statistical evidence.
- Europe PMC records are cited external context and remain separate from the computed result.
- Every run records method, data joins, outputs, checksums where available, model timing, and
  reported token usage where the local backend supplies it.

## Current public TCGA-LUAD example

The included TCGA-LUAD workflow uses a UCSC Xena STAR matrix and matching GDC metadata. It:

1. verifies that the matrix is gene-by-sample and losslessly `log2(count + 1)`;
2. recovers integer counts only after that check;
3. normalizes TCGA barcodes and retains exact `Primary Tumor` and `Solid Tissue Normal` labels;
4. executes ClawBio RNA-seq DE with the PyDESeq2 backend;
5. annotates ENSG IDs locally and runs separate up/down local MSigDB pathway tests;
6. retrieves Europe PMC context for the completed top signals; and
7. writes figures, full tables, annotated PDF/Markdown, provenance, and suggested next skills.

## Layout and run order

```text
OnKoLoop/
  experiments/       ordered entry points
  generator/         paper-grounded alternative-hypothesis system
  ui/                standalone study planning and hypothesis review app
  pipeline/          requirements, provider, capability, reporting modules
  nextflow/          workflow-managed DE pipeline (validate -> DE -> enrich -> figures)
  tools/             self-contained local Nextflow install (experiments/setup.sh)
  inputs/papers/     place paper PDFs here
  outputs/           all runs, reports, tables, figures, and workflow diagram
```

The data-analysis stage can also run under Nextflow: `nextflow/` is a standalone DSL2
pipeline over the same validated Python modules (see `nextflow/README.md`), runnable
directly on local matrices (`-profile local|slurm|test`) or selected by the agentic
executor with `BIOEXEC_ANALYSIS_BACKEND=nextflow`.

| Entry point | Purpose |
|---|---|
| `setup.sh` | One-shot setup: Nextflow engine into `tools/`, Harmonizome mirror + index, optional ClawBio check (`SETUP_CLAWBIO=1`). Idempotent. |
| `run.sh` | The one run entry point: offline test board first (`SKIP_TESTS=1` to skip), then the real paper+data job. Point `BUNDLE=` at a directory holding the main paper and its supplementary PDF (auto-paired by filename), or set `PAPER=`/`SUPP=`. |
| `archive/` | Everything granular: individual setup stages, `13_run_all_tests.sh` (the full offline board), `02_gwasmeta_paper_data.sh` (the paper+data engine `run.sh` delegates to), `09_run_manuscript_corpus.sh` (batch submit over a paper directory), closed-loop and model-matrix experiments. All still runnable in place. |

### CAFCW 2026 multi-model benchmark

The controlled conference benchmark lives in `experiments/cafcw_2026/`. It evaluates five
contrasted local models in both `paper` and `paper+data` modes with three repeats per cell
(30 runs total), then emits run-level and aggregate tables plus PNG/PDF comparison figures.
Submit its dependency graph with:

```bash
bash experiments/cafcw_2026/submit_all.sh
```

See `experiments/cafcw_2026/README.md` for the fixed components, interpretation boundary, and
output locations. Internal model scores are audit measures, not biological-correctness labels.

Set `ONKOLOOP` to this directory on RCC. The existing `hypoLoop_gpu` Conda environment and
`/scratch/suranap/hypoloop_data/` resource directory retain their old infrastructure names;
they are external paths, not the OnKoLoop application name.

## Minimum RCC validation

After copying this `OnKoLoop/` directory to RCC and activating the existing environment, run:

```bash
export ONKOLOOP=/scratch/suranap/git_dir/OnKoLoop
cd "$ONKOLOOP"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
pip install -e generator/
bash experiments/setup.sh
bash experiments/archive/00_gwasmeta_checks.sh
```

The Harmonizome setup discovers every current, non-archived dataset from the official download
catalog, mirrors the cancer-focused profile's gene-association files by default, and builds an
offline searchable index at `$BIOEXEC_HARMONIZOME/harmonizome.sqlite`. The profile selects
cancer-specific resources such as CCLE/COSMIC/Achilles plus cross-cancer pathway and GWAS context;
it avoids downloading every artifact from every catalog dataset. Re-running resumes from completed files.
`manifest.json` records every URL, byte count, SHA-256, failure, evidence role, and independence
group. These processed associations guide concept coverage and gene prioritization; they never
become an automatic supported/refuted verdict. When the index is attached, grounded ranking
records bounded Harmonizome hits beside the OptimusKG and Biomni-lake signals, including each
hit's evidence role and independence group; its contribution is intentionally smaller than an
analysis-ready lake hit. To mirror the full catalog instead, run:

```bash
HARMONIZOME_PROFILE=all bash experiments/archive/00_setup_harmonizome.sh
```

OptimusKG is a separate local Parquet graph selected by `$BIOEXEC_KG`; Harmonizome's index is
selected by `$BIOEXEC_HARMONIZOME`. Neither is downloaded during an analysis run. `preflight`
reports whether each local store is actually attached. Europe PMC and Paperclip/Evidence API
remain separate, opt-in network sources; they are not required to query these local indexes.
The Harmonizome gene metadata endpoint responds, but it does not return the `associations` field
the current optional online fallback expects; keep `BIOEXEC_HARMONIZOME_ONLINE` unset rather than
relying on that fallback until its API route is corrected.

The check automatically resolves the paper and warms the shared public-data cache. A later
GWASMeta paper+data run reuses that release rather than downloading it again.

GPU SLURM launchers use `--no-requeue` because OnKoLoop runs are not resumable checkpoints: a
scheduler requeue would otherwise repeat unseeded generation under the same job ID and leave an
incomplete run directory behind. Each job derives a private Ollama port from `SLURM_JOB_ID` and
stops only the Ollama server it started, so colocated jobs cannot share a localhost model server
or charge work to the wrong GPU allocation.

For another GWAS paper, no downloader edit is needed:

```bash
sbatch --export=ALL,PAPER=/absolute/path/to/another_gwas_paper.pdf \
  experiments/02_gwasmeta_paper_data.sh
```

The resolver currently has a validated GWAS Catalog adapter. For another study design it exits
as unsupported instead of choosing unrelated data; adding GEO/SRA/ENCODE adapters is separate
capability work.
