# Open-Co-Scientist external comparator

This protocol adds [Open-Co-Scientist](https://github.com/guy915/Open-Co-Scientist) as a
separately executed comparator. It is an independent Co-Scientist-inspired system, not Google's
proprietary system and not a Python dependency of OnKoLoop.

## Pinned implementation

- Repository: `https://github.com/guy915/Open-Co-Scientist`
- Release: `v1.0.0`
- Commit: `7a2e597bcb54364e754e0c46f580c9dca68d9d6a`
- Install/runtime requirements recorded by the upstream project: Python 3.12, Node.js 22.13+,
  and Bun 1.3.14.

Use an isolated clone and environment; do not install its dependencies into OnKoLoop:

```bash
git clone https://github.com/guy915/Open-Co-Scientist.git open-co-scientist
cd open-co-scientist
git checkout 7a2e597bcb54364e754e0c46f580c9dca68d9d6a
make setup
make start
```

Follow the pinned revision's setup instructions for provider credentials and create a run through
its own UI/API. Do not copy credentials into OnKoLoop config, benchmark artifacts, or manuscript
files. Its deterministic offline mode is only a wiring check, not a scientific comparison.

## Comparison protocol

1. Use only a public research question and public source materials. Never send cohort-derived,
   unpublished, or otherwise controlled findings to the external service.
2. Freeze the exact question, paper/source version, literature-access settings, model identifier,
   and run date for both systems. Record the Open-Co-Scientist run ID and its pinned commit beside
   the corresponding OnKoLoop output.
3. Use an identical frontier model only if the pinned Open-Co-Scientist revision can be configured
   to the same provider/model used by the existing `experiments/argo_2026/` run. If it cannot, label
   the result an exploratory system comparison, not a controlled model comparison.
4. Compare outputs on predeclared human-rated dimensions (claim grounding, citation validity,
   novelty, testability, and usefulness). Preserve the systems' separate outputs; do not merge
   model-generated judgments into biological ground truth.
5. Verify every proposed citation independently in Europe PMC. Treat passage-level entailment and
   usefulness scores as candidate evidence, not truth labels.

This external system has its own literature retrieval, provider configuration, and evaluation
implementation. The protocol deliberately avoids vendoring it or silently changing OnKoLoop's
model-provider path.
