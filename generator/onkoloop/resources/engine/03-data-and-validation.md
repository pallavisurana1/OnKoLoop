# Data and statistical validation

Before looking at outcome values, specify the cohort, inclusion criteria, unit of
analysis, variables, contrasts, missing-data policy, test/model, covariates,
multiple-testing plan, alpha, and sensitivity checks. Confirm that observations
are independent or use a method that handles repeated measures, clustering, or
matching. Check whether each requested variable is genuinely measured; do not
invent proxy values.

For every dataset, document the authoritative source, release/version, license,
access date, file checksums, data dictionary, sample count before/after filtering,
and any transformation. Keep patient-level data in approved storage. Do not
upload private datasets or credentials to hosted LLMs.

Separate three evidence levels:

- **Computationally tested:** the prespecified analysis ran on identified data.
- **Statistically supported/unsupported:** report effect size, uncertainty,
  assumptions, comparator, and limitations; avoid a binary label alone.
- **Independently validated:** a separate cohort/experiment replicated the
  finding or a justified external validation was performed.

P-Bench evaluates statistical task outputs against its benchmark keys. Its
decision accuracy and p-value error do not validate OnKoLoop hypotheses or
clinical claims. Report the task subset, benchmark commit, exclusions, failed
tasks, alpha, and model/runtime setup.

Never call a hypothesis validated when provisioning or analysis did not complete.
