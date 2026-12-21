# Manuscript 2026 experiments (Randi/CRI)

Runs every model in `models.tsv` on five tasks, then builds the manuscript figures.

| Figure | What it shows | Produced by |
|---|---|---|
| 1 `figure1_workflow` | Paper/data → claim ledger → retrieval → competing hypotheses → critical review → analysis contracts → optional execution → reports; local vs hosted model options; proposed vs executed | `make_figures.py` (no runs needed) |
| 2 `figure2_scifact` | A macro F1; B support / contradiction / insufficient-evidence F1; C confusion matrices (D rationale F1 with `--with-rationale`) | `run_scifact.py` |
| 3 `figure3_hypotheses` | IDO1 and neoantigen panels: grounding, testability, controls, distinction from source claims, expert-rated usefulness | `run_hypotheses.py` + expert ratings |
| 3b `figure3b_benchmarks` | P-Bench (all tasks vs BioDSA tasks), BioDSA-1K hypothesis validation on cBioPortal cohorts, and BiomniBench-DA, with 95% CIs | `run_pbench.py`, `run_biodsa1k.py`, `run_biomnibench.py` |
| 4 `figure4_matched_examples` | Local vs frontier hypothesis for the same source claim: mechanism, evidence, confounder, decisive test, scores | `run_hypotheses.py` |
| 5 `figure5_validation` | Paper claims checked against OptimusKG, Harmonizome and Europe PMC; hypotheses built on confirmed claims, per model | `validate_claims.py` |
| 6 `figure6_reasoning_map_<paper>` | Reasoning map: evidence → source claims → hypotheses → confounder and decisive test | `validate_claims.py` + hypotheses |
| S1 `figureS1_compute` (optional) | Runtime by stage, tokens, GPU-hours, peak GPU memory, retries, failures | `--only S1` |

Figures are 180 mm wide (double column) with 6–7.5 pt sans-serif text, saved as vector PDF plus 600 dpi PNG. The font is the first available of `$MS_FONT`, Arial, Helvetica, Liberation Sans, DejaVu Sans. Titles and notes go to `figure_captions.md` as draft legends rather than inside the figures. Each figure also writes the numbers it plots as a `.csv` for the supplement.

## 0. One-time setup (login node)

```bash
export ONKOLOOP_HPC_CONFIG=/scratch/$USER/hpc.env
cd /scratch/$USER/git_dir/PyPi
bash experiments/manuscript2026/prepare.sh
```

The first run creates `/scratch/$USER/onkoloop_secrets.env` (chmod 600). Put your `OPENROUTER_API_KEY`, `NVIDIA_NIM_API_KEY` and (if needed) `HF_TOKEN` in it, then run `prepare.sh` again. It installs `litellm`/`huggingface_hub`, downloads SciFact, P-Bench, BiomniBench-DA and BioDSA-1K into `$ONKO_DATA_ROOT`, plus any cBioPortal studies BioDSA-1K needs into `$PUBLIC_DATA_DIR/cbioportal`, checks every model ID and the judge (`check_models.py --ping`), and pulls missing Ollama weights. The 70B+ models are 40–70 GB each.

Before submitting:

- **`models.tsv`**: one line per model. Prefix a line with `#` to switch it off. `ngpus` sets the GPU request for local models (2 for the 70B/120B models). Set `gres_type` (e.g. `nvidia_h200-141gb`) to force one GPU type. `check_models.py` lists the newest Claude/GPT/Gemini IDs and the free (`:free`) OpenRouter models, so you can update IDs.
- **`judge.json`**: one fixed judge for every compared run. It must not be one of the evaluated models. Pick it before any run and don't change it during the study.

## 1a. Two-stage study (benchmark → top 3 → IDO1)

```bash
bash experiments/manuscript2026/pipeline.sh all       # stage 1 now; stage 2 is queued to start when stage 1 ends
bash experiments/manuscript2026/pipeline.sh status    # items done per model, job states
```

1. **Stage 1 (benchmark).** Every enabled model in `models.tsv` (local Ollama, Gemini free tier, OpenRouter `:free`, NIM) runs SciFact (200 claim–abstract pairs) and BioDSA-1K (60 tasks) through the OnKoLoop LLM layer. Every model gets the same fixed, label-stratified subset. Set `MS_SCIFACT_N` / `MS_BIODSA_N` to change the sizes, or 0 for the full sets.
2. **Ranking.** `select_top.py` scores each model as mean(SciFact macro-F1, BioDSA-1K macro-F1) with 95% bootstrap intervals. It writes `selection/leaderboard.csv` and `selection/top_models.txt` under `$ONKO_HPC_ROOT/manuscript2026/`.
   - Models below 90% coverage of the item set are left out, so a free-tier model stopped by a daily cap isn't ranked on a partial subset.
   - The fixed judge is never selected.
   - It warns when the #3 and #4 intervals overlap.
3. **Stage 2 (IDO1).** The top `MS_TOP_K` (3) models generate hypotheses on `manuscript/ido1.pdf` (`MS_REPS`, 3 replicate runs) with the fixed judge.

Free tiers have per-day caps. A job that hits one ends with status `quota_exhausted` and keeps its results. Run `pipeline.sh benchmark` again the next day and only missing items are re-run. When coverage is complete, run `pipeline.sh select-and-run`. To rank or re-run by hand: `pipeline.sh select`, then `pipeline.sh run-top`.

## 1. Submit

```bash
export ONKO_AUTO_GPU_PARTITIONS=gpuq,sxmq        # GPU partitions that passed sbatch --test-only
bash experiments/manuscript2026/submit.sh --dry-run
bash experiments/manuscript2026/submit.sh                           # all models x all tasks
bash experiments/manuscript2026/submit.sh --tasks hypotheses --models local
bash experiments/manuscript2026/submit.sh --tasks scifact,pbench --models frontier
MS_ARGS_PBENCH="--source biodsa" bash experiments/manuscript2026/submit.sh --tasks pbench
```

- **What gets submitted:** one Slurm job per (model, task). Local models get a GPU job; Ollama spreads multi-GPU models across all allocated GPUs (`OLLAMA_SCHED_SPREAD=1`). Hosted models (NIM, OpenRouter) get a CPU job on `ONKO_KG_SLURM_PARTITION`.
- **Re-running:** re-submitting is safe because finished cells are skipped.
- **Tracking:** job IDs go to `$ONKO_HPC_ROOT/manuscript2026/submitted.tsv` and logs to `$ONKO_HPC_ROOT/manuscript2026/logs/`.
- **Defaults:** 3 replicate runs per paper per model (`MS_REPS`); both manuscript PDFs (`MS_PAPERS`); walltimes are set via `MS_TIME_<TASK>`.
- **Internet:** jobs check outbound HTTPS first. Hosted models, the hosted judge and Europe PMC need it. If Randi compute nodes have no outbound access, ask RCC about proxy settings. P-Bench predictions are still saved in that case; score them on a login node with `python run_pbench.py --model <key> --score-only`.

## 2. Expert review (Figure 3 usefulness)

```bash
python experiments/manuscript2026/collect.py review-sheets --top 3
```

This writes blinded `hypothesis_ratings.csv` and `pairwise_comparisons.csv` per paper under `$ONKO_HPC_ROOT/manuscript2026/human_review/`. Send only those two files to the experts. `review_key.csv` (hypothesis → model) stays with you.

## 3. Figures

```bash
bash experiments/manuscript2026/figures.sh \
  --human .../human_review/ido1/hypothesis_ratings_completed.csv \
  --human .../human_review/neoantigen/hypothesis_ratings_completed.csv \
  -- --local-model llama33-70b --frontier-model or-claude --reference-model or-claude
```

This runs `validate_claims.py` (reads OptimusKG and Harmonizome from `BIOEXEC_KG`/`BIOEXEC_HARMONIZOME`), then `collect.py tables`, then `make_figures.py`. Figures go to `manuscript/figures/` and tables to `$ONKO_HPC_ROOT/manuscript2026/tables/`.

## What the numbers mean (put this in the methods)

- **Hypothesis metrics**
  - Grounding: linked source claim + evidence coverage.
  - Testability and controls: onkoloop's lexical audit heuristics.
  - Distinction: 1 − Jaccard overlap with the cited claim.
  - Judge scores: from the fixed judge.

  None of these are biological validation. Expert ratings are the human measure.
- **Biological validation (Fig. 5–6)**
  - What is checked: whether a *paper claim* agrees with prior knowledge (a KG relation between the claim's entities, Harmonizome associations, Europe PMC assessments).
  - What it does not show: that a new hypothesis is true.
  - Absence from a database is not evidence against a claim.
- **SciFact**
  - Setting: oracle abstracts, SciFact dev set. Retrieval is not evaluated.
  - Failed or unparseable predictions count as NOT_ENOUGH_INFO and are reported as `n_errors`.
- **P-Bench**
  - Scores reject/fail-to-reject agreement and p-value error against the keys. Method choice is not scored.
  - Failures count as wrong in the figure.
  - The model's code runs on a private copy of the table and never sees the cache directory.
- **BioDSA-1K**
  - Task: the model analyses the linked cBioPortal study files with code and decides supported / not supported / not verifiable.
  - Scoring: accuracy and macro-F1 against the benchmark label, plus type I error (calls a false hypothesis supported) and type II error (misses a supported one).
  - Tasks whose studies aren't staged are skipped and counted.
  - The schema is discovered at run time: run `python run_biodsa1k.py --inspect` once.
- **BiomniBench-DA**
  - Scores are rubric-judged by the fixed judge as an approximation. These are not official BiomniBench scores, which use Phylo's trajectory evaluator.
  - The dataset schema is discovered at run time. Run `python run_biomnibench.py --inspect` once and pass `--field-map` if field names differ.
- **Model-written code** runs with a timeout in a temp directory and without API keys in its environment. It is not a security sandbox.

Cite SciFact (Wadden et al., 2020), BioDSA-1K (Wang et al., 2025), cBioPortal, P-Bench/Fisher-R1 (arXiv:2608.07437), BiomniBench (Phylo), OptimusKG, Harmonizome and Europe PMC.

## Self-test (no GPU, keys or internet)

```bash
bash experiments/manuscript2026/tests/selftest.sh
```

This starts a fake Ollama server and builds synthetic fixtures, then runs every runner, the resume check, `validate_claims`, `collect`, review sheets and all figures. Its numbers are meaningless by design.
