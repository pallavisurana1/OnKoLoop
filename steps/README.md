# OnKoLoop 2026 study — organised in steps

Run everything with one command from the cluster login node:

```bash
cd <your OnKoLoop checkout>
bash steps/submit_all.sh                       # steps 0-6, 5 base + 5 multi-GPU Ollama models
SUBMIT_ARGO=1 ARGO_BASE_URL=http://localhost:<port>/v1 bash steps/submit_all.sh   # also the frontier (Argo) models
SKIP="4 5" bash steps/submit_all.sh            # skip steps;  INCLUDE_LARGE=0 skips the multi-GPU models
```
Everything lands in `outputs/onkoloop2026/<BENCHMARK_ID>/` with one sub-folder per step. Each step folder has its own
README, the scripts for that step only, and (for steps 2-5) a `run_array.sh` for the Ollama models and a
`run_argo.sh` for the Argo frontier models. Shared settings (paths, model tables, repeats) are in `common.sh`.

| Step | Question it answers | Folder | Main output | Paper figure |
|---|---|---|---|---|
| 0 | Is everything installed, and are the input papers staged? | `step0_setup/` | `step0_setup/public_data`, `manuscript/validation_pairs/` | – |
| 1 | What testable claims does OnKoLoop pull out of each paper? | `step1_claims/` | `step1_claims/<paper>.json`, `claims_index.tsv` | supp |
| 2 | Does OnKoLoop score the flawed paper of each pair lower than its matched comparator? | `step2_retracted_pairs/` | `comparison/pairs_summary.md` | Fig 2c, 2d |
| 3 | How do the models compare on GWASMeta, and what hypotheses come out? | `step3_gwasmeta/` | `comparison/gwasmeta_model_summary.csv` | Fig 2a, 2b, 3, 4 |
| 4 | Does OnKoLoop beat simply asking the same model for hypotheses? | `step4_plain_llm_baseline/` | `comparison/baseline_summary.md` | Fig 2e, 2f |
| 5 | Does its evidence-labelling hold up on a public benchmark (SciFact)? | `step5_public_benchmarks/` | `step5_public_benchmarks/scifact/*/metrics.json` | supp |
| 6 | Turn all of the above into tables and figure panels | `step6_figures/` | `manuscript_figures/` | Fig 1-5 |

Model arms: **base** = `models.tsv` (5 models, 1 GPU each), **large** = `models_large.tsv` (GPT-OSS 120B, Llama 3.3 70B, Qwen 2.5
72B, DeepSeek R1 70B, Nemotron Super 120B; submitted with `--gres=gpu:$LARGE_GPUS`, default 2 GPUs / 160G / 16 h, edit the
table or the `LARGE_*` variables to match your nodes), **argo** = `experiments/argo2026/models.tsv` (frontier models).
Pull the large models first (`ollama pull gpt-oss:120b`, ...); step 0 fails fast if one is missing.

Dependency order: step 0 first; steps 1-5 run in parallel after it; step 6 collects whatever finished (re-run it any time).

Directory map of one result folder:
```
outputs/onkoloop2026/<id>/
  step0_setup/  step1_claims/  step2_retracted_pairs/{status,cells}  step3_gwasmeta/{status,paper,paper_data}
  step4_plain_llm_baseline/{status,cells}  step5_public_benchmarks/{scifact,clinvar}
  comparison/ (tables)   manuscript_figures/ (one file per sub-panel)
```
Honest limits: scores are model-generated audit metrics, not proof a hypothesis is true; step 2 has only 5 pairs (report
concordance and effect size, not significance); the Argo baseline is scored by the same Argo model (self-judging).
