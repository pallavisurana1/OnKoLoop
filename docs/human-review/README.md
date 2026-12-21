# Human hypothesis review sheets

These CSV templates are designed for OnKoLoop's generated hypotheses. Open them
in Excel, Google Sheets, or another spreadsheet editor. Make working copies before
editing; do not enter human scores into the templates themselves.

For installed-package users, export the same CSVs with:

```python
from onkoloop import export_resources

export_resources("onkoloop-review-templates", kind="human-review")
```

## 1. Prepare one rating row per hypothesis

Start with [`hypothesis_ratings_template.csv`](hypothesis_ratings_template.csv).
Replace `H1` and `H2` with the stable IDs from `hypotheses.json`, paste each
hypothesis statement, and add one row for every additional hypothesis. Each
reviewer completes a separate copy or set of rows. Leave unknown or unassessed
scores blank.

Rate each field from 1 to 5:

| Field | What to assess |
|---|---|
| `biological_plausibility` | Is the proposed mechanism credible in this cancer and model context? |
| `novelty` | Does it add a meaningful, non-obvious idea beyond the source paper and known work? |
| `testability` | Is there a feasible experiment or analysis that could distinguish it from alternatives? |
| `evidence_strength` | How strong is the available evidence supporting this specific hypothesis? Do not use the model's score. |
| `clinical_relevance` | Would resolving it matter to a defined cancer-biology or translational question? |
| `overall_priority` | Considering the above, how strongly should it be prioritized for follow-up? |

Use the same anchors for each metric: **1** very low, **2** low, **3** moderate,
**4** high, **5** very high. Record reviewer confidence (1–5) and explain
important judgments or uncertainty in `comments`.

## 2. Make pairwise choices

Use [`pairwise_comparisons_template.csv`](pairwise_comparisons_template.csv) as
the column template. The example row compares `H1` and `H2` on `overall_priority`.
Replace those IDs and add one row for every unique hypothesis pair. For a fair
comparison, show the reviewer both hypotheses and ask which one they would
prioritize for the stated criterion. Set `winner_id` to the chosen hypothesis ID
or `tie`; add confidence from 1 to 5 and a short rationale. Keep one row per
reviewer and comparison. Do not combine reviewers' choices.

For `n` hypotheses, create all `n(n-1)/2` unique pairs for the selected criterion.
The complete set makes the comparison graph connected for Bradley-Terry fitting.
If you collect more than one criterion, use a separate criterion value on each
row (for example `overall_priority` or `testability`).

## 3. Use the files with OnKoLoop

The recommended workflow is [notebook 03: Human validation](../../notebooks/03_human_validation.ipynb).
Paste the run's actual hypothesis IDs and statements into its input cell; it
generates correctly populated rating and pairwise CSVs in
`outputs/human_review/`. Those generated files are preferable when there are
more than two hypotheses because the notebook creates the full pair schedule.
Fill them in, save them, then run the notebook's summary and Bradley-Terry cells.

The Python API can also create the run-specific sheets:

```python
from onkoloop import create_human_review_template

files = create_human_review_template(
    [
        {"id": "H1", "statement": "Paste the first generated hypothesis."},
        {"id": "H2", "statement": "Paste the second generated hypothesis."},
    ],
    "outputs/human_review",
)
print(files["ratings_csv"], files["comparisons_csv"])
```

Bradley-Terry estimates relative strengths from pairwise human choices. It
describes reviewer preference, not biological truth; review the raw ratings,
rationales, disagreements, and evidence separately.
