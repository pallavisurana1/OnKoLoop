# Step 4 — baseline: "just ask the model"
**Question:** does OnKoLoop's machinery (claim ledger, expert agents, retrieval, gate) improve on one plain prompt?
**What runs:** `plain_llm_baseline.py` gives the same model the paper text and one prompt ("propose N testable hypotheses"),
then scores those hypotheses with the SAME evidence attachment and critic OnKoLoop uses, and writes the same
`hypotheses.json` format. `run_array.sh` (Ollama) / `run_argo.sh` (frontier) cover GWASMeta and all 10 pair papers.
**Outputs:** `comparison/baseline_summary.md`, `baseline_vs_onkoloop.csv`, `baseline_pairs_separation.csv`.
**Read it as:** compare only metrics both systems have (overall, novelty, feasibility, support, falsifiability, specificity,
evidence coverage). Claim linkage and the comparison gate need the claim ledger, which the baseline lacks by design.
**Self-test (offline):** `python steps/step4_plain_llm_baseline/plain_llm_baseline.py --self-test`
