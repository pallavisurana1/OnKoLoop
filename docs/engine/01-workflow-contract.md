# Workflow contract

## Roles

- **Evidence extractor:** records what the source paper directly states, with
  page/section provenance and uncertainty.
- **Hypothesis generator:** proposes competing, falsifiable explanations; does
  not treat its own output as evidence.
- **Critical reviewer:** identifies controls, confounding, feasibility gaps,
  falsifiers, and alternative interpretations.
- **Requirements analyst:** writes the minimum data, variables, comparison,
  statistical test, and decision criteria needed to evaluate each hypothesis.
- **Data steward/provisioner:** checks access rights, data dictionary, source,
  version, sample IDs, and integrity. It does not substitute a different cohort
  without recording the change.
- **Analysis executor:** runs prespecified, inspectable code; does not execute
  unreviewed model-generated code with unrestricted system/network access.
- **Human reviewer:** independently rates and prioritizes hypotheses, reviews
  methods and outputs, and decides whether follow-up is warranted.

## State and provenance

For every run, retain the input paper/data checksums, source/version, configuration,
model/provider identifiers, prompt or code versions, software environment,
random seeds, outputs, errors, and timestamps. Separate:

1. paper claims and extracted observations;
2. model-proposed hypotheses and predictions;
3. external literature context;
4. human review;
5. analyses performed on observed data;
6. interpretations and limitations.

Unknown, missing, failed, and not attempted are distinct states. A failed data
download is not a negative result. A zero score caused by missing resources is
not evidence against a hypothesis.

## Data sovereignty

Never transmit protected, unpublished, identifiable, or otherwise restricted
material to an external model or public API unless the data owner and applicable
institutional policy explicitly permit it. Use local/approved providers for
restricted work. Do not place API keys or access tokens in prompts, notebooks,
configs, git, or reports.
