# OnKoLoop generator

Extracts source claims, proposes competing hypotheses, attaches evidence, and scores cards.
Run commands below from the repository root. See [setup](../README.md).

```bash
python3 -m pip install -e ./generator
# Hosted model support, when needed:
python3 -m pip install -e './generator[api]'
onkoloop run --paper path/to/paper.pdf --mode paper_only \
  --config generator/configs/default.json --out-dir outputs/generator_run
```

Repeat `--paper`, `--paper-analysis`, or `--data` for multiple inputs. Modes:
`paper_only`, `data_only`, `paper_data`. Use `onkoloop run --help` for options.
Outputs include `hypotheses.json`, Markdown and PDF reports, provenance, and audit metrics.

## Judge and retrieval

Set `judge.provider` (`ollama` or `litellm`) and `judge.model` independently of generator
models. The default `judge.model="auto"` selects a different installed Ollama completion model
(prefer `deepseek-r1:8b`, then `deepseek-r1:14b`). It chooses once per run and fails clearly if
no alternative is available. An explicit judge matching a generation model is rejected unless
`judge.allow_self_judging=true` is deliberately set. The resolved judge is recorded in outputs.
Environment overrides:
`ONKO_LOOP_JUDGE_PROVIDER`, `ONKO_LOOP_JUDGE_MODEL`. Compare runs using the same judge.
All six critic scores must be finite numbers in [0,1]. Scores are subjective, not verdicts.

Public API lookups are on by default: Europe PMC evidence, Semantic Scholar recommendations,
OpenAlex context, and Harmonizome fallback when local context is missing. Queries leave the machine.
No key is required; `S2_API_KEY` is optional. Related papers are context, not confirmation.
For offline generation, use `--no-internet` (or `internet=false` / `ONKO_LOOP_INTERNET=0`).
Individual services can be disabled with `pubmed.enabled=false`, `semantic_scholar.enabled=false`,
or `BIOEXEC_HARMONIZOME_ONLINE=0`. Mock runs remain offline. Optional `OPENALEX_API_KEY`
provides OpenAlex authentication. API availability, errors, and claim lookup statuses are recorded
in `run_meta.public_api_status`; failures are not evidence that no relevant papers exist.

Rescore saved hypotheses without regenerating evidence; outputs retain original metrics
and record new averages under `rescore_metrics`:

```bash
PYTHONPATH=generator python3 -m onko_loop.rescore \
  --config generator/configs/fixed_judge.example.json \
  --out-dir outputs/rescored path/to/hypotheses.json
```

## Checks

```bash
PYTHONPATH=generator python3 -m unittest discover -s generator/onko_loop -t generator -p 'test_*.py'
PYTHONPATH=generator python3 -m onko_loop.benchmark --out-dir outputs/structural_benchmark
```

The mock benchmark checks software structure using synthetic responses, not scientific accuracy.
`configs/` contains profiles; `scripts/` contains extraction and submission-artifact helpers.
