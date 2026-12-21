# OnKoLoop

OnKoLoop turns cancer-research papers and datasets into traceable claims,
competing hypotheses, analysis plans, and reports. Generated hypotheses and
model scores are proposals for review—not scientific validation.

## Get started

Install the Python package from this checkout:

```bash
python -m pip install -e "./generator[api,eval]"
```

Run the generator on a paper:

```bash
onkoloop run --paper paper.pdf --mode paper_only \
  --config generator/configs/default.json --out-dir outputs/my-run
```

For the repository's full provisioning and analysis workflow, see
[`run_onkoloop.sh`](run_onkoloop.sh) and the [setup guide](generator/README.md).
Hosted models and public literature services may send data outside your machine;
check provider and institutional policies before use.

## Guides and review

- [Notebooks](notebooks/README.md): package quickstart, P-Bench, hosted models,
  cluster examples, and the IDO1 case study.
- [Expert review](notebooks/03_human_validation.ipynb): notebook-generated review
  sheets plus [CSV templates and the scoring guide](docs/human-review/README.md).
  Completed pairwise choices feed the notebook's Bradley–Terry analysis.
- [LLM engine guides](docs/README.md): a six-file Markdown workflow kit for
  Claude, ChatGPT, Antigravity, and other project-based assistants.
- [UChicago Randi/CRI workflow](experiments/cri/README.md): full Slurm run steps,
  GPU availability checks, and automatic partition selection.
- [Cluster examples](examples/cluster/README.md): generic Slurm and Polaris PBS templates.

## Repository

- `generator/` — installable `onkoloop` Python package and package guide.
- `pipeline/` — data provisioning and analysis components used by the full workflow.
- `notebooks/`, `docs/`, `examples/` — tutorials, LLM guides, and cluster templates.
- `experiments/`, `validation/` — research runs and evaluation tooling.
- `ui/` — optional local study-planning and hypothesis-review app; not required
  for package or command-line use.
- `manuscript/` — manuscript files.
