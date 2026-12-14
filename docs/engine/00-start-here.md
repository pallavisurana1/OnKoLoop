# OnKoLoop engine kit for LLM projects

Use this folder as project instructions for an LLM workspace (ChatGPT Projects,
Claude Projects, Antigravity, or another assistant). Upload the complete `engine/`
folder, the relevant source paper, and only the data that the project is authorized
to use. These documents describe a reproducible research workflow; they are not a
replacement for the Python package, a statistical runtime, or a domain expert.

## Required workflow

1. Read `01-workflow-contract.md` and `02-hypothesis-generation.md`.
2. Record paper claims separately from generated hypotheses.
3. Use `03-data-and-validation.md` to identify a testable, available dataset and
   write an analysis plan before examining outcomes.
4. Ask a human reviewer to complete the rating and pairwise-preference forms
   described in `04-human-review.md`.
5. Execute a prespecified analysis with auditable code and raw inputs. Report
   limitations and provenance using `05-reporting-and-reproducibility.md`.

Do not claim a hypothesis is validated because an LLM agrees with it, because
literature is consistent with it, or because a dataset could not be obtained.
P-Bench task keys measure benchmark answer agreement, not oncology truth.

## Human input is required

Before any machine-generated hypothesis is called a research priority, a human
reviewer must provide 1–5 ratings for biological plausibility, novelty,
testability, evidence strength, clinical relevance, and overall priority. The
reviewer must also make blinded pairwise choices for the stated criterion.
Retain reviewer IDs, confidence, rationale, and disagreements. Do not silently
replace missing scores with model scores.

The package can export these guides and create CSV forms:

```python
from onkoloop import create_human_review_template, export_resources

export_resources("onkoloop-project-kit", kind="engine")
create_human_review_template(hypotheses, "human_review")
```
