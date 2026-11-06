# Hypothesis Loop Agentic - Biology PI/Mentor System
<img width="820" height="409" alt="image" src="https://github.com/user-attachments/assets/6f4381e7-8b52-4c22-9428-397a9fd87d6d" />

### Approach V1

This is a cleaned and extended version of the uploaded `OnKoLoop` project. It keeps the original idea of a blackboard-style hypothesis loop, but packages it as a runnable codebase with:

- biology-only domain expert agents: PI mentor, molecular biology, biochemistry, biophysics, computational biology, and critical reviewer
- three operating modes: `paper_only`, `data_only`, `paper_data`
- one file, repeated flags, or directory/corpus inputs for papers and data
- local-only mode using Ollama and open-weight models
- DGX Spark/GB10 local NVIDIA Nemotron profile
- optional API mode through LiteLLM for ChatGPT/OpenAI, Gemini, Claude, and other providers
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

## Clean paper extraction

Before sending a paper to a model, create a local, provenance-preserving JSON
representation. It keeps page boundaries, detected sections, extraction warnings, and
normalized text separate from the model-generated claim ledger:

```bash
PYTHONPATH=generator python3 -m onko_loop.cli extract-paper \
  --paper manuscript/OnKoLoop_V1.pdf \
  --out outputs/paper_extraction.json
```

Add `--with-claims --model-profile local_open_weight` to run the configured model over the
section-labelled context and attach `claims` to the same JSON artifact. Claims are still
review material: each retains its excerpt, status (`finding`, `interpretation`, `proposal`, or
`limitation`), scope, and (when returned by the model) source pages/section. Scanned PDFs are
reported with an explicit warning rather than silently passing empty text to the model.

## Reusing completed paper-analysis JSON

The completed extractor artifact can be used directly, avoiding a second claim-extraction
pass. One or two artifacts are supported; with two inputs, claim IDs are prefixed `P1-` and
`P2-` and agents are instructed to compare the papers:

```bash
PYTHONPATH=generator python3 -m onko_loop.cli run \
  --paper-analysis /path/paper_analysis_qwen32b_complete.json \
  --paper-analysis /path/second_paper_analysis.json \
  --mode paper_only \
  --model-profile local_open_weight \
  --out-dir outputs/paired_analysis
```

The JSON artifact is a good **seed**, not a complete truth set. If it contains only 10 claims
and 3 hypotheses, those are the extractor's configured limits. Increase those limits in the
standalone extraction script or use a chunk/map-reduce pass before treating the artifact as a
complete paper representation. OnKoLoop preserves all claims and hypothesis seeds that are
present; it does not silently invent omitted claims.

For a complete large-paper pass, use the bundled Ollama script. It processes every detected
section in bounded chunks, merges duplicate claims, and supports paired papers:

```bash
PYTHONPATH=generator python3 generator/scripts/try_paper_extraction.py \
  --paper manuscript/IsoTumorEx.pdf \
  --paper manuscript/second_paper.pdf \
  --model qwen3:32b \
  --output outputs/paired_paper_analysis.json
```

The generator also records optional local context from OptimusKG, Harmonizome, and the Biomni
data lake when their existing environment variables are configured (`BIOEXEC_KG`,
`BIOEXEC_HARMONIZOME`, and `BIOEXEC_LAKE`). These rows are explicitly labeled as priors/context
and are never treated as independent statistical evidence.

The submission-artifact helper creates a framework specification, run-metric table, top-hypothesis
data, a human-validation template, and deterministic PNG plots:

```bash
PYTHONPATH=generator python3 generator/scripts/make_submission_artifacts.py \
  --run outputs/paired_analysis/hypotheses.json \
  --out-dir outputs/journal_submission
```

For replication, the root helper combines extraction, the OnKoLoop run, and journal artifacts:

```bash
bash run_onkoloop.sh --quick --paper manuscript/IsoTumorEx.pdf
bash run_onkoloop.sh --quick --paper manuscript/paper1.pdf --paper manuscript/paper2.pdf
```

It writes one timestamped directory containing `paper_analysis.json`, the OnKoLoop outputs,
CSV/JSON tables, and `journal_submission/figures/fig2a_model_comparison.png`,
`fig3_top_hypotheses.png`, and `fig5_economics.png`. Set `MODEL`, `MODEL_PROFILE`,
`CHUNK_CHARS`, `INTERNET=1`, or `OUT_DIR` to reproduce a configured variant. If matplotlib is
not installed, the pipeline still writes the data artifacts and records the plotting limitation
in `figures_manifest.json`.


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
