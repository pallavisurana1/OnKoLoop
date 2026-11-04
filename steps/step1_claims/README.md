# Step 1 — manuscript → structured claims (JSON)
**Question:** what testable claims does OnKoLoop extract from each paper (GWASMeta + the 10 pair papers)?
**What runs:** `run.sh` calls `onko_loop.cli extract-paper --with-claims` once per paper with one fixed model
(`STEP1_MODEL`, default `nemotron-3-nano:30b`) so claim sets are comparable. Each JSON holds the paper's sections plus a claim
list (id, claim, type, status finding/interpretation/proposal, entities, caveat).
**Outputs:** `step1_claims/<paper>.json`, `claims_index.tsv` (one row per paper), `claims_overview.md` (first claims of
each paper in plain language, for a quick read).
**Note:** steps 2–5 re-extract claims inside the full pipeline; step 1 is the inspectable record of that stage.
