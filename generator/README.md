# Hypothesis Loop Agentic - Biology PI/Mentor System
<img width="820" height="409" alt="image" src="https://github.com/user-attachments/assets/6f4381e7-8b52-4c22-9428-397a9fd87d6d" />

### Approach V1

This is a cleaned and extended version of the uploaded `OnKoLoop` project. It keeps the original idea of a blackboard-style hypothesis loop, but packages it as a runnable codebase with:

- biology-only domain expert agents: PI mentor, molecular biology, biochemistry, biophysics, computational biology, and critical reviewer
- three operating modes: `paper_only`, `data_only`, `paper_data`
- one file, repeated flags, or directory/corpus inputs for papers and data
- local-only mode using Ollama and open-weight models
- DGX Spark/GB10 local NVIDIA Nemotron profile
- direct OpenAI API support for ChatGPT models, without LiteLLM
- optional LiteLLM routing for Gemini, Claude, and other configured providers
- optional local AirLLM inference for supported Hugging Face model architectures
- user-controlled internet access: `--internet` or `--no-internet`
- public literature/concept lookup through OpenAlex when internet is enabled
- PDF, Markdown, and JSON outputs
- two workflows: results/table reproducibility and hypothesis generation
- LifeSciBench-inspired evaluation metrics and a validation protocol
- Polaris/Sophia ALCF batch scripts

> Important: local open-weight models are the only reliably free model path once you have compute access. OpenAI, Anthropic/Claude, Gemini, and similar APIs may have credits or free tiers, but availability and pricing change. The code supports them as optional adapters, but local/open-weight mode is the default.

## Folder layout

```text
onko_loop/          Python package
configs/                  JSON configs
scripts/                  setup + model-pull helpers
slurm/                    Polaris/Sophia job scripts
examples/                 tiny dry-run paper/data
tests/                    smoke tests
legacy_original/          original uploaded project files, excluding .venv/cache/output
```

## Install locally

```bash
cd onko_loop_agentic
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Option A: fully local, no internet during run

Install and start Ollama, then pull models:

```bash
bash scripts/pull_local_models.sh gpu_small
ollama serve
```

## Option A2: DGX Spark / GB10 with NVIDIA Nemotron models

For your DGX Spark-style system, use the NVIDIA-local profile:

```bash
cd onko_loop_agentic
bash scripts/update_local_models.sh dgx_spark_nemotron
bash scripts/run_dgx_spark_local.sh examples/tiny_paper.txt examples/tiny_data.csv outputs/dgx_spark_test
```

For a broader freely available/open-weight local set, pull:

```bash
bash scripts/update_local_models.sh dgx_spark_open
```

Then run with `configs/dgx_spark_nemotron.json` or edit the config to swap in Qwen, DeepSeek-R1, OpenBioLLM, or BioMistral. On GB10/DGX Spark systems, `nvidia-smi` may show unified memory differently from ordinary discrete GPUs; the practical test is whether Ollama can load the selected model.

Run:

```bash
onko-loop run \
  --paper examples/tiny_paper.txt \
  --data examples/tiny_data.csv \
  --mode paper_data \
  --no-internet \
  --model-profile local_open_weight \
  --config configs/default.json \
  --out-dir outputs/local_test

# run the fast version
cd ~/onko_loop_agentic
source .venv/bin/activate

onko-loop run \
  --paper examples/PanCanSurana.pdf \
  --mode paper_only \
  --no-internet \
  --model-profile local_nvidia_nemotron \
  --config configs/dgx_spark_quality.json \
  --out-dir outputs/PanCanSurana_nemotron
```

## Option B: dry-run without any model downloads

This validates the pipeline and generates outputs using deterministic placeholder responses:

```bash
onko-loop run \
  --paper examples/tiny_paper.txt \
  --data examples/tiny_data.csv \
  --mode paper_data \
  --no-internet \
  --model-profile dry_run \
  --config configs/mock_dryrun.json \
  --out-dir outputs/mock_test
```

## Direct OpenAI API (ChatGPT)

The `openai_direct` model profile calls OpenAI's Chat Completions API directly through
`requests`; it does not install or use LiteLLM. Configure an API key in the process environment
and select the exact model ID available to your account:

```bash
export OPENAI_API_KEY="..."
```

Edit `openai.model` in `configs/openai_direct.json`, then run:

```bash
onko-loop run \
  --paper manuscript.pdf \
  --supplement manuscript_supplement.pdf \
  --mode paper_only \
  --config configs/openai_direct.json \
  --out-dir outputs/openai_review
```

The adapter sends the generation prompt to OpenAI. It uses local deterministic embeddings for
retrieval, so it does not send the paper corpus to OpenAI's embeddings endpoint. API use may incur
charges. Keep `internet` and literature integrations disabled unless you explicitly want those
separate outbound requests.

## Larger models: local AirLLM

AirLLM is available as an opt-in local backend for Hugging Face model IDs and local model
directories. From `generator/`, install it separately
(`python3 -m pip install -e '.[airllm]'`) and select `--model-profile local_airllm`; set
`airllm.model` in your config to a model compatible with
your AirLLM, Transformers, and hardware versions. The default is
`mistralai/Mistral-7B-Instruct-v0.3`, a public Mistral-family starting point. Its
layer-wise weight loading can reduce peak accelerator memory, but it does not make inference
fast or eliminate host RAM, checkpoint disk-space, or disk-throughput requirements. Model
support is architecture- and platform-specific; validate the exact model and environment
before a full run. JSON mode adds a prompt instruction but does not constrain decoding, so
check output compliance for real runs. Large models such as Kimi may need architecture-specific
dependencies or remote model code and are not guaranteed to run through this generic adapter.
AirLLM's README currently limits macOS support to Llama/Mistral architectures; validate local
hardware and architecture compatibility before attempting larger models such as Kimi.

AirLLM is not a serving API, so this backend loads one model in-process and reuses it across
agent roles; it does not provide parallel requests, a model sweep, or multimodal image input.
For Kimi-scale inference, use an existing, configured frontier-model path or a separately
deployed inference server; this change does not add another remote provider integration.

## Paperclip Evidence API literature review

The optional hosted Evidence API at `https://paperclip.gxl.ai/api/v1` retrieves candidate
passages supporting, refuting, or contextualizing source-paper claims. This is separate from
the `paperclipai/paperclip` agent-orchestration repository; OnKoLoop uses the hosted
`POST /claims/support` service, not Paperclip as an installed dependency. The feature is off by
default. Enabling it sends the selected source-paper claim text (up to six claims by default)
outside the machine; it does not send dataset summaries, cohort values, or full manuscript
excerpts. Do not enable it for unpublished or controlled findings.

Set the API key only in the environment and opt in via a config file:

```bash
export PAPERCLIP_API_KEY="..."
```

```json
{
  "evidence_api": {
    "enabled": true
  }
}
```

Pass that file with `--config`. The biomedical pipeline bridge's network guard allowlists the
configured API host and Europe PMC's identifier-lookup host only when the feature is enabled
and logs the disclosure. Direct `onko-loop run` commands do not use that bridge guard; the same
explicit opt-in still sends claim text. Each returned PMID/DOI is independently looked up in
Europe PMC. The run writes
`manuscript_opportunities.md` alongside
`source_claim_ledger.json`, preserving passage, support/refute grouping, model version, identifier
verification, and retraction metadata. Unverified references are explicitly marked and must not
be added to a bibliography. These passages are leads for human review, not truth labels or
automatic manuscript edits. Europe PMC's own claim search remains separately opt-in through
`pubmed.enabled`.

Frontier-model validation continues to use the existing `experiments/argo_2026/` configuration;
the Evidence API is a retrieval source, not a model-provider route. The separate pinned
Open-Co-Scientist comparator setup and controlled-use protocol is in
`experiments/open_coscientist/README.md`.

## Corpus inputs

Use repeated flags or directories for many papers/datasets:

```bash
onko-loop run \
  --paper papers/ \
  --paper review.pdf \
  --data omics.csv \
  --data validation_tables/ \
  --mode paper_data \
  --no-internet \
  --model-profile local_open_weight \
  --out-dir outputs/corpus_run
```

### Reading papers with supplements

Pass supplementary material separately. PDF/text supplements retain page/section provenance;
Excel and delimited supplementary tables are streamed into searchable sheet summaries and
row-range chunks with sheet and row provenance:

```bash
onko-loop run \
  --paper manuscript.pdf \
  --supplement manuscript_supplement.pdf \
  --supplement supplementary_tables.xlsx \
  --supplement supplementary_table.tsv \
  --mode paper_only \
  --model-profile local_open_weight \
  --out-dir outputs/manuscript_review
```

Workbook sheets report their detected table title, columns, row count, non-empty counts, numeric
ranges, and sample records. Full table rows remain available to lexical retrieval; table summaries
participate in semantic retrieval. Excel workbooks can also be supplied with `--data`, where each
worksheet is summarized with its schema and sample records. Retrieved passages and extracted
claim excerpts retain source filename, section/sheet, page or row range, and detected figure/table
references. `paper_claim_evidence_map.md` links source claims to those locations;
`supplement_table_summary.md` reports each supplied table's dimensions, columns, numeric ranges,
and sample rows for review; this descriptive inventory does not establish statistical significance
or validate the paper's conclusions. `evidence_graph.json` carries the same claim-to-passage edges.
If the main text appears to
reference supplementary material but no supplement was supplied, the map calls out that
limitation. Section-aware chunks are the default, with fixed-window chunking retained as a
baseline through `retrieval.chunking_strategy`. Per-agent retrieval queries are anchored to their
assigned source claim, scope, entities, and excerpt.

Each generated comparison card is checked against deterministic scope, provenance, prediction,
and test requirements. A failed card receives one constrained revision attempt; the gate is
rerun unchanged, and an unrepaired card remains excluded from ranked output. Failed-run
diagnostics retain the rejected card and its exact gate issues in `run_failure.json`.
If claim extraction fails, the fallback prioritizes scientific statements from the abstract,
results, and discussion, excludes disclosures/references, and records the extraction failure.
Supplement text and tables are used as evidence, not as the source paper's claim ledger.

Run a deterministic, offline chunking diagnostic on a paper/supplement pair with:

```bash
PYTHONPATH=generator python3 experiments/reading_ablation.py \
  --paper manuscript.pdf \
  --supplement manuscript_supplement.pdf \
  --out outputs/reading_ablation.json
```

This self-retrieval diagnostic is not a relevance or scientific-accuracy benchmark. A real
chunking quality comparison needs human-labeled relevant passages. Late chunking is not enabled:
the existing embedding interface does not expose contextual token-level embeddings needed to
implement it faithfully.

## Modes

- `paper_only`: agents synthesize the manuscript/corpus only.
- `data_only`: agents reason from a structured data summary only.
- `paper_data`: agents combine paper context and data summary.

## Workflows

- `--workflow reproduce`: Part 1. Extract important reported results, identify tables to reproduce, generate one Python script per table, run each script on the original data, and compare reproduced tables cell-by-cell against the original data tables.
- `--workflow hypothesis`: Part 2. Generate new and alternative hypotheses, future directions, validation plans, evidence classifications, and review-style scores.
- `--workflow full`: Run both. Outputs are written under `reproduction/` and `hypothesis/` subfolders.

Examples:

```bash
onko-loop run \
  --paper paper.pdf \
  --data original_data/ \
  --mode paper_data \
  --workflow reproduce \
  --no-internet \
  --config configs/dgx_spark_legacy_deepseek.json \
  --out-dir outputs/reproduce_run
```

```bash
onko-loop run \
  --paper paper.pdf \
  --data original_data/ \
  --mode paper_data \
  --workflow full \
  --no-internet \
  --config configs/dgx_spark_legacy_deepseek.json \
  --out-dir outputs/full_run
```

## Internet toggle

- `--no-internet`: no public literature lookup; use local corpus/data only.
- `--internet`: uses OpenAlex public metadata/abstract lookup for concepts related to the paper. This is designed for concept/literature grounding, not for copying text.

## Outputs

Each run writes:

```text
hypotheses.json          machine-readable hypotheses, evidence, metrics, run metadata
hypotheses_report.md     readable report
hypotheses_report.pdf    final PDF for sharing/review
```

Reproduction runs write:

```text
important_results.json       extracted important paper results and table specs
scripts/                     one generated Python script per reproduced table
reproduced_tables/           generated CSV tables and notes JSON files
reproduction_report.json     table-level and cell-level evaluation
reproduction_report.md       readable reproducibility report
reproduction_report.pdf      PDF reproducibility report
```


## Metrics included

The metrics module is intentionally conservative and paper-review-friendly:
<img width="756" height="370" alt="image" src="https://github.com/user-attachments/assets/bacde0a3-078c-43c7-9513-9016e8d1d658" />

- novelty
- feasibility
- support from retrieved evidence
- falsifiability/testability
- biological specificity
- risk of overclaiming
- biological grounding term score
- hypothesis lexical diversity
- evidence label balance
- computable testability
- control adequacy
- evidence coverage
- claim-specificity audit
- domain-agent balance

For publication-quality validation, use blind expert ranking, ablations, inter-rater agreement, and literature novelty audits. The generated PDF includes this protocol.

## Common commands

```bash
onko-loop preflight --config configs/default.json
onko-loop preflight --config configs/default.json --check-model
onko-loop run --paper my.pdf --mode paper_only --no-internet --out-dir outputs/paper_only
onko-loop run --data my.csv --mode data_only --no-internet --out-dir outputs/data_only
onko-loop run --paper my.pdf --data my.csv --mode paper_data --internet --out-dir outputs/full
```

## RUNS (July 2026 - PS)
## Pan-Cancer Model Evaluation

This section documents the execution pipeline for hypothesis generation sweeps and automated table reproduction across multiple open-weight LLMs using Ollama.

#### Step 1A: Initialize Environment and Execute Model Sweep
```bash
cd ~/onko_loop_agentic
source .venv/bin/activate

python scripts/run_ollama_model_sweep.py \
  --paper examples/PanCan_Surana.pdf \
  --mode paper_only \
  --workflow hypothesis \
  --base-config configs/dgx_spark_legacy_deepseek.json \
  --model-profile local_open_weight \
  --out-root outputs/PanCan_Surana \
  --models \
    qwen3:32b \
    deepseek-r1:32b \
    qwen2.5-coder:32b \
    nemotron-cascade-2:latest \
    nemotron-3-nano:30b \
    qwen3:14b \
    deepseek-r1:14b \
    "hf.co/bartowski/OpenBioLLM-Llama3-8B-GGUF:Q4_K_M" \
    "hf.co/MaziyarPanahi/BioMistral-7B-GGUF:Q4_K_M" \
    phi4:latest \
    llama3.1:8b

# Compile results from all test profiles into a centralized CSV matrix
python scripts/compare_hypothesis_reports.py \
  outputs/PanCan_Surana/* \
  --csv outputs/PanCan_Surana/comparison.csv

# Render performance evaluation plots based on the comparison matrix
python scripts/plot_model_comparison.py \
  outputs/PanCan_Surana/comparison.csv \
  --out-dir outputs/PanCan_Surana

```
