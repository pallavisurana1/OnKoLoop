# Step 3 — GWASMeta.pdf, models compared
**Question:** how do the models compare on the main paper, and what hypotheses do they propose?
**What runs:** `run_array.sh` (Ollama; models × methods in `methods.tsv` (hybrid only; `methods_full.tsv` is the old
3-way ablation) × `REPEATS_GWAS`, in two modes: `paper` and `paper+data` with the checksummed GWAS Catalog table) and
`run_argo.sh` (frontier models, same two modes). `compare.py` aggregates the local models.
**Outputs:** `comparison/gwasmeta_model_summary.csv`, `gwasmeta_all_runs.csv`, `gwasmeta_benchmark_summary.json` (missing/failed
cells are listed, never dropped), plus the raw hypotheses (`<mode>/cells/*/…/generator/hypotheses.json`, `report.pdf`) that
feed Figures 3 and 4 (top hypotheses, human validation).
**Read it as:** the scores are model-generated audit metrics, not biological correctness; the collector never names a winner.
