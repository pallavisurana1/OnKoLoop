# CAFCW 2026 controlled model benchmark

This benchmark runs five deliberately contrasted local models and three execution methods in
two OnKoLoop modes, with three independent repeats per cell:
5 models x 3 methods x 2 modes x 3 repeats = 90 runs. The methods are validated adapters only,
validated-first hybrid, and agentic planner/coder execution. The source paper, prompt, retrieval
settings, fast/extraction model, critic model, top-k, data files, and scoring code are held fixed.
Model-generated audit scores are descriptive;
they are not biological correctness labels and the collector does not automatically name a winner.

Submit the entire dependency graph from the RCC login node:

```bash
cd /scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop
bash experiments/cafcw_2026/submit_all.sh
```

The check runs first. If it fails, neither experiment array starts. The collector runs after both
arrays terminate and records failed/missing cells rather than silently dropping them. Results are
written beneath `outputs/cafcw2026/<benchmark-id>/comparison/`.

Interpret the comparison on two axes: hypothesis-generation quality by model and validation
reliability/completion by method. A `not_assessable` result from the validated-only method is an
honest contract mismatch, not a failed hypothesis and not a refutation.

The paper+data mode automatically resolves GWASMeta.pdf by DOI/PMID and uses one fixed,
checksummed NHGRI-EBI GWAS Catalog table shared by every benchmark cell. Rows from the source
PMID and exact phenotype-matched other publications are explicitly labeled. The latter support
cross-publication comparison, but the table remains curated association data—not full summary
statistics, individual-level data, or automatic proof of independent replication. TCGA-LUAD/
RNA-seq is not used. External Europe PMC metadata lookup is live and the GWAS release is cached
with URL, retrieval time, headers and SHA-256 provenance.

## Free OpenRouter reference run

`run_openrouter_gpt.sh` runs the same paper and paper+data workflow through OpenRouter's
zero-cost free-model router. It is a separate cloud reference run; it does not alter or resubmit
the 90-cell local-model benchmark. The default is `openrouter/free`, which chooses from the free
models currently available for each request. You may set `OPENROUTER_MODEL` to a specific slug,
and paid IDs require `ALLOW_PAID_MODELS=1`. The selected route is written into a per-run model
registry and generator config, so application routing remains registry-driven.

```bash
cd /scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop
read -rsp 'OpenRouter API key: ' OPENROUTER_API_KEY; echo
export OPENROUTER_API_KEY
sbatch --export=ALL experiments/cafcw_2026/run_openrouter_gpt.sh
```

For a lower-cost first check, run only paper mode with one carried-forward hypothesis:

```bash
RUN_MODES=paper TOP_K=1 sbatch --export=ALL experiments/cafcw_2026/run_openrouter_gpt.sh
```

The job sends the paper, supplement, prompts, and the public paper+data table to OpenRouter.
Do not point `PAPER`, `SUPPLEMENT`, or `PUBLIC_DATA` at controlled or private patient data.

## Manuscript benchmark precautions (September 4 review)

The collector retains all 90 expected cells and all 30 groups, including groups with zero
completed runs; duplicate cells and malformed status records abort collection. A run with a
report is a workflow completion, not evidence that a hypothesis is biologically correct.
Runtime and token figures currently cover the generator only, excluding downstream execution
and judging. Cloud generation logs requested and returned model IDs and reported token counts.

The GWAS adapter reports catalog recurrence descriptively. It cannot establish cohort
independence or harmonized effect direction, so catalog rows alone cannot authorize a
directional hypothesis verdict, even when another publication contains the same variant.

For OpenRouter, choose an explicit model ID for model comparisons. `openrouter/free` is a
random router and belongs in a router baseline, not a single-model comparison. The reference
launcher also changes the supplement, extraction/critic roles, retrieval embeddings, and
hypothesis budget relative to the local grid; do not pool those runs as a controlled model sweep.
Paid model IDs are accepted only with `ALLOW_PAID_MODELS=1`; no paid calls are made by setup.
Use an account/key spending limit before a paid run. The public model catalogue check only
checks listing availability, not whether the supplied API key can perform inference.

Example (replace the model ID with a currently available explicit ID):

```bash
OPENROUTER_MODEL='provider/model-id' ALLOW_PAID_MODELS=1 RUN_MODES=paper TOP_K=1 \
  sbatch --export=ALL experiments/cafcw_2026/run_openrouter_gpt.sh
```

MCP connects tools and data sources; model inference remains an API/model-provider choice.
Hold any MCP tool set and retrieval snapshot fixed across comparison cells.
