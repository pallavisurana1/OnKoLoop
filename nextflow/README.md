# OnKoLoop Nextflow DE pipeline

Standalone, workflow-managed route for the bulk RNA-seq differential-expression analysis:
`validate → DE (native PyDESeq2 or ClawBio) → annotate/enrich → figures`. Every process is a
thin wrapper in `bin/` over the same versioned modules in `pipeline/biomedical_executor`, so
this route and the agentic executor run identical scientific code and emit the same artifact
contract (`deseq2_results.tsv`, `deseq2_fdr_0.05.tsv`, `pca.png`, `ma_plot.png`,
`local_de_manifest.json`, plus optional annotation/pathway tables and the analysis figure).

## Setup (everything locally installed)

```bash
bash experiments/00_setup_nextflow.sh     # installs the self-contained launcher into tools/
```

This downloads the pinned all-in-one Nextflow distribution into `tools/nextflow` and keeps
`NXF_HOME` inside the repo (`tools/nxf_home`), so nothing is written to `~/.nextflow` and no
system-wide install is needed. Only requirement: Java 17+ on PATH (`module load java` on RCC).
Python dependencies come from the existing conda env (`hypoLoop_gpu`).

## Runs

```bash
# Offline smoke test on the seeded toy fixture (160 genes x 8 samples)
tools/nextflow run nextflow/main.nf -profile test

# Local data
tools/nextflow run nextflow/main.nf -profile local \
  --matrix   /scratch/suranap/data/XENA/LUAD_gene_counts/TCGA-LUAD.star_counts.tsv \
  --clinical /scratch/suranap/data/XENA/LUAD_gene_counts/TCGA-LUAD.gdc_clinical_biospecimen.tsv \
  --outdir   outputs/runs/nf_luad

# RCC SLURM
tools/nextflow run nextflow/main.nf -profile slurm --matrix ... --clinical ...

# ClawBio backend instead of native PyDESeq2
tools/nextflow run nextflow/main.nf -profile local --backend clawbio --matrix ... --clinical ...
```

Use `-resume` to reuse cached stages after an interruption. `--factor/--contrast_a/--contrast_b`
override the TCGA defaults for non-TCGA designs (`sample_id` + condition column sample sheets
are supported by the same `_assign_groups` join the executor uses).

## Agentic integration

Set `BIOEXEC_ANALYSIS_BACKEND=nextflow` and the capability executor routes the validated
DE contract through this pipeline (`coscientist/nextflow_de.py`), returning the standard
`LocalDEResult` bundle to the report layer. The launcher is found via `$ONKOLOOP_NEXTFLOW`,
`tools/nextflow`, or `PATH`, in that order.

## Boundaries

Validation refuses matrices that are not raw counts or verified `log2(count+1)`; groups below
the `MIN_GROUP=3` floor fail fast at the first stage. Annotation/enrichment and figures are
optional interpretation layers: when OptimusKG/lake/matplotlib are absent they write an
`*_status.json` explaining why and the DE tables stand on their own. Nothing in this pipeline
sends data off the machine.
