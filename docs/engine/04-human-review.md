# Human hypothesis review and preference modeling

## Per-hypothesis ratings

For each machine-generated hypothesis, a reviewer fills each 1–5 field:

| Metric | What the reviewer assesses |
|---|---|
| `biological_plausibility` | Is the mechanism compatible with established biology and the stated context? |
| `novelty` | Does the idea add a meaningful, non-obvious angle beyond the source claim? |
| `testability` | Can a clear, feasible test distinguish it from alternatives? |
| `evidence_strength` | How strong is the *available evidence* for this hypothesis, not merely its plausibility? |
| `clinical_relevance` | Could resolving it matter for a defined cancer-biology or translational question? |
| `overall_priority` | Should this hypothesis be prioritized over others for follow-up? |

Use 1 = very low, 2 = low, 3 = moderate, 4 = high, and 5 = very high. A reviewer
must fill the scores rather than accept machine scores. Keep comments and
reviewer confidence; missing ratings remain missing.

## Pairwise comparisons and Bradley-Terry

For each criterion, compare the two hypotheses shown and enter the preferred
hypothesis ID or `tie`, plus confidence and a short rationale. Avoid comparing a
hypothesis with itself. For interpretable aggregate strengths, comparisons must
form a connected graph: every hypothesis must be linked by at least one path.
If possible, have reviewers assess hypotheses independently before group
discussion and preserve each reviewer ID.

OnKoLoop's optional Bradley-Terry analysis estimates relative preference
strengths from these human choices. Its likelihood-ratio test compares the
equal-strength null with a model assigning each hypothesis a strength. Ties are
approximated as half a win for each side. The p-value describes the entered
preference data under the model; it does not measure scientific truth or
inter-reviewer reliability. Inspect disagreement and the raw choices rather
than reporting only a rank.

Do not combine a Bradley-Terry ranking with P-Bench statistical correctness
into one score: they answer different questions.
