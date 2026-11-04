# Step 2 — flawed vs matched comparator papers (confidence check)
**Question:** run through the unchanged pipeline, does OnKoLoop give the flawed paper of each pair lower scores than its matched
comparator? "Flawed" = retracted or later critiqued (see `manuscript/validation_pairs/pairs_key.tsv`). The label is never given
to the pipeline. OnKoLoop does not check retraction status today, so a null result means "the scores don't track paper
soundness", not "the tool is broken". (Folder name kept for path stability.)
**What runs:** `run_array.sh` (Ollama; one SLURM task per paper × model × `REPEATS_PAIRS`) and `run_argo.sh` (frontier). Both
use paper mode and the hybrid method on the main-text PDF only. `compare.py` joins results with `pairs_key.tsv`.
**Outputs:** `comparison/pairs_summary.md` (readable), `pairs_separation_summary.csv` (per model × metric: mean difference
comparator − flawed, bootstrap CI, pairs in the expected direction, sign test), `pairs_all_runs.csv`.
**Read it as:** positive difference = flawed paper scored lower, as hoped. With 5 pairs the smallest possible two-sided
sign-test p is 0.0625, so report counts like "4 of 5 pairs" plus the effect size.
**Caveat:** if a PDF itself carries a retraction notice or watermark the pipeline may react to that text.
