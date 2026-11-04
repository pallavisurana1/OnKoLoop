# Step 5 — public benchmarks
**5a SciFact (claim ↔ abstract):** tests OnKoLoop's evidence labelling (SUPPORT / CONTRADICT / NEUTRAL) against expert labels on the
SciFact dev split (CC BY-NC; test labels are hidden). One component, not hypothesis quality. `fetch_scifact.sh` downloads it
(the tarball URL could not be verified when written; the script header gives a git fallback), `run_array.sh` / `run_argo.sh`
score each model, `scifact_eval.py` computes accuracy, macro-F1 and the majority-class baseline.
**5b ClinVar (optional):** `clinvar.sh` runs the existing ACMG known-answer harness; skips cleanly if its data is not staged.
**Outputs:** `step5_public_benchmarks/scifact/<model>/{metrics.json,predictions.csv}`; panel `supp/figS_scifact_evidence_labelling`.
**Self-test (offline):** `python steps/step5_public_benchmarks/scifact_eval.py --self-test`
Other public benchmarks worth adding later: TruthHypo and the date-split hypothesis benchmark (hypothesis quality), BixBench
(analysis agents; expensive).
