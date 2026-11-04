# Step 0 — setup and checks
**What it does:** (login node, `submit_all.sh`) copies the 5 flawed + 5 comparator main-text papers from
`manuscript/validation_pairs/source/<pair>/{flawed,comparator}.pdf` to `manuscript/validation_pairs/P01A.pdf … P05B.pdf` (neutral names;
`pairs_key.tsv` records which is flawed) via `stage_pairs.py`. (SLURM job, `run.sh`) then checks every model, data folder and
test, and downloads the fixed GWAS Catalog table used for the paper+data runs.
**Run alone:** `python steps/step0_setup/stage_pairs.py --src <pairs dir> --out-dir manuscript/validation_pairs`
**Source layout:** `<pair>/flawed.pdf` + `<pair>/comparator.pdf` (the raw `<pair>/flawed/paper/*.pdf` layout from onkoloop_tools also works).
Main text only; supplements and critiques are not used. If a pair is ambiguous the script stops and lists the files. "Flawed" means retracted or later critiqued, so step 2 tests flawed-vs-comparator, not
strictly retraction.
