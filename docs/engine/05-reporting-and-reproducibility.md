# Reporting and reproducibility checklist

A useful report states:

- question, source claim, and machine-generated hypotheses;
- human reviewer metrics and pairwise preferences, including missingness and
  disagreement;
- dataset identity, version, license/access, cohort and sample flow;
- prespecified analysis, assumptions, effect size, uncertainty, p-value, and
  decision threshold;
- every run, including failed provisioning, failed execution, and not-attempted
  stages;
- artifact checksums, code/config versions, model/provider, and environment;
- what is exploratory, benchmark-only, computationally tested, or independently
  replicated;
- limitations, alternative explanations, and required expert review.

Do not report LLM-generated text as a result. The machine may help draft an
interpretation only after the structured metrics are available; a researcher
must verify it against the numerical outputs and source files.
