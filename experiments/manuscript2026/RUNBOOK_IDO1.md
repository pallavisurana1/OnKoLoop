# IDO1 run checklist (local models + Nemotron 3 Super judge)

Plan: 6 local models generate IDO1 hypotheses (3 replicates each). Then one separate job scores every
hypothesis with a fixed judge (Nemotron 3 Super 120B, which isn't one of the tested models). Then the figures are built.

| Role | Models |
|---|---|
| Tested on IDO1 | qwen25-32b, deepseek-r1-32b, deepseek-r1-70b, gptoss-20b, gptoss-120b, llama33-70b |
| Judge (phase 2) | nemotron-3-super:120b (86.8 GB, 1 × H200) |
| Benchmarks | SciFact + BioDSA-1K, all done except deepseek-r1-70b SciFact (job 19803170, resumes from 155/200) |
| Left out | Gemini 3.5 Flash (free-tier daily limit), Gemini/NIM IDO1 (API) |

---

## 0. Every new terminal: set up the shell

```bash
cd /scratch/$USER/git_dir/PyPi
unset PYTHONPATH
conda activate "$ONKO_CONDA_ENV"     # path to your onkoloop conda env (set once in ~/.bashrc)
export ONKOLOOP_HPC_CONFIG=/scratch/$USER/hpc.env
source experiments/hpc/paths.sh
source /scratch/$USER/onkoloop_secrets.env
```

## 1. One-time: set the judge  ☐

```bash
cat > experiments/manuscript2026/judge.json <<'EOF'
{
  "_comment": "Fixed phase-2 judge: Nemotron 3 Super 120B on Ollama, in its own H200 job. Not one of the IDO1 models.",
  "provider": "ollama",
  "model": "nemotron-3-super:120b",
  "ollama": {"temperature": 0, "num_predict": 4096, "num_ctx": 16384}
}
EOF
grep -q nemotron3-super-judge experiments/manuscript2026/models.tsv || \
  printf 'nemotron3-super-judge\tollama\tnemotron-3-super:120b\tNemotron 3 Super 120B (judge)\tlocal\tNVIDIA\t1\tnvidia_h200-141gb\n' \
  >> experiments/manuscript2026/models.tsv
```

Check that Randi has the two-phase code: `grep -c deferred-to-phase-2 experiments/manuscript2026/run_hypotheses.py` should print `1`.
If it prints `0`, sync the repo to Randi first.

## 2. Submit IDO1 phase 1 (generation)  ☐

Already submitted: qwen25-32b, deepseek-r1-70b, llama33-70b. Submit the rest:

```bash
MS_PAPERS=$PWD/manuscript/ido1.pdf MS_REPS=3 \
  bash experiments/manuscript2026/submit.sh --tasks hypotheses --models gptoss-120b,gptoss-20b,deepseek-r1-32b
```

From now on, always pass `--models` / `MS_MODELS`, so the judge entry in models.tsv is never benchmarked.

## 3. Check progress (repeat until done)  ☐

```bash
squeue -u $USER                                                           # queued / running jobs
bash experiments/manuscript2026/pipeline.sh status                        # items done per model
grep -h "DONE hypotheses" $ONKO_HPC_ROOT/manuscript2026/logs/ms_hypotheses_*.out   # finished IDO1 jobs
```

You're done when there are **6** `DONE hypotheses … failures=0` lines (one per model) and
DeepSeek-R1 70B SciFact shows 200/200.

If a run failed, see why:

```bash
ls -t $ONKO_HPC_ROOT/manuscript2026/logs/ms_hypotheses_* | head
tail -25 $ONKO_HPC_ROOT/manuscript2026/logs/ms_hypotheses_<model>_<jobid>.out
```

After fixing the cause, resubmit just that model (finished replicates are skipped):

```bash
MS_PAPERS=$PWD/manuscript/ido1.pdf MS_REPS=3 \
  bash experiments/manuscript2026/submit.sh --tasks hypotheses --models <model>
```

## 4. Phase 2: judge all hypotheses (only after step 3 is complete)  ☐

```bash
bash experiments/manuscript2026/pipeline.sh judge
squeue -u $USER
tail -5 $ONKO_HPC_ROOT/manuscript2026/logs/ms_judge_nemotron3-super-judge_*.out
```

You're done when the log ends with `DONE judge: scored N/N cards`. If some cards are unscored, or more runs
finished later, run `pipeline.sh judge` again; it only scores what's missing.

## 5. Tables and figures  ☐

```bash
bash experiments/manuscript2026/figures.sh
```

Outputs go to `manuscript/figures/` (PDF, PNG and CSV per figure, plus `figure_captions.md`) and to
`$ONKO_HPC_ROOT/manuscript2026/tables/`.

---

## Optional

- **Second judge** (robustness): after step 4, judge again with GPT-OSS 120B and compare how
  well the two judges agree. It skips its own hypotheses automatically. This needs a small code change; ask first.
- **More local models**, e.g. MedGemma 2: run
  `ONKO_OLLAMA_MODEL_TAGS="medgemma2:26b" bash experiments/hpc/setup_ollama.sh`, add a line to
  models.tsv (`medgemma2-26b<TAB>ollama<TAB>medgemma2:26b<TAB>MedGemma 2 26B<TAB>local<TAB>Google<TAB>1<TAB>-`),
  then `MS_MODELS=medgemma2-26b bash experiments/manuscript2026/submit.sh --tasks scifact,biodsa,hypotheses`
  (with `MS_PAPERS=$PWD/manuscript/ido1.pdf MS_REPS=3` for the IDO1 part).
- **Gemini 3.5 Flash**: run once per day: `MS_MODELS=gemini35-flash bash experiments/manuscript2026/pipeline.sh benchmark`.
  It takes about a week to finish because of the free-tier limit.

## Notes for the methods

- Phase 1 generation runs with judging deferred. Phase 2 scores every card with one fixed judge,
  blinded to the model that wrote it, with cards shuffled, temperature 0 and rubric `ms2026-judge-v1`.
- The judge never scores hypotheses produced by its own model (self-judging is skipped).
- Literature checks in these runs use OnKoLoop's built-in Europe PMC step. Paperclip / Semantic
  Scholar clients exist (`generator/onkoloop/literature_evidence.py`) but aren't yet wired in.
