# CAFCW 2026 controlled model benchmark

This benchmark runs five deliberately contrasted local models in two OnKoLoop modes, with
three independent repeats per cell: 5 models x 2 modes x 3 repeats = 30 runs. The source paper,
prompt, retrieval settings, fast/extraction model, critic model, top-k, data files, and scoring
code are held fixed. Only the swept model changes. Model-generated audit scores are descriptive;
they are not biological correctness labels and the collector does not automatically name a winner.

Submit the entire dependency graph from the RCC login node:

```bash
cd /scratch/suranap/git_dir/OnKoLoop
bash experiments/cafcw2026/submit_all.sh
```

The check runs first. If it fails, neither experiment array starts. The collector runs after both
arrays terminate and records failed/missing cells rather than silently dropping them. Results are
written beneath `outputs/cafcw2026/<benchmark-id>/comparison/`.

The paper+data mode automatically resolves GWASMeta.pdf by DOI/PMID and uses one fixed,
checksummed NHGRI-EBI GWAS Catalog table shared by every benchmark cell. Rows from the source
PMID and exact phenotype-matched other publications are explicitly labeled. The latter support
cross-publication comparison, but the table remains curated association data—not full summary
statistics, individual-level data, or automatic proof of independent replication. TCGA-LUAD/
RNA-seq is not used. External Europe PMC metadata lookup is live and the GWAS release is cached
with URL, retrieval time, headers and SHA-256 provenance.
