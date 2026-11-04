# Step 6 — comparison tables and manuscript figures
`run.sh` runs the three `compare.py` scripts and `make_manuscript_figures.py`. **Every sub-panel is its own PNG + PDF + CSV**
(the CSV is the exact data plotted) so you can arrange them freely.
Fig 1 `fig1/fig1_framework.json` (editable) · Fig 2 a–f models, retracted pairs, baseline · Fig 3 a–f top-3 hypotheses across
models (+ `fig3_hypothesis_discussion.md`) · Fig 4 a–d top-3 GWASMeta hypotheses + human validation
(`human_validation_template.csv` → save ratings as `human_validation_ratings.csv`, re-run) · Fig 5 a–f economics
(`--pricing`, `--gpu-usd-per-hour` optional; costs are never guessed) · `supp/` (hypotheses, SciFact, claims per paper).
Re-run any time: `sbatch --export=ALL,BENCHMARK_ID=<id> steps/step6_figures/run.sh`  ·  offline test: `python make_manuscript_figures.py --self-test`
