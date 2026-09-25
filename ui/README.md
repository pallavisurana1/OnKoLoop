# OnKoLoop UI

A standalone, local-first workspace for planning studies and reviewing OnKoLoop
hypothesis output. It runs independently of OpenScience. No OpenScience account,
server, plugin, or source checkout is needed.

## Start the app

Install Bun 1.3.14 (the version pinned in `package.json`), then from the repository root:

```bash
cd ui
bun install --frozen-lockfile
bun run dev
```

Open **http://127.0.0.1:4173**. The first screen contains a clearly labeled
illustrative study. You can explore it without installing Python dependencies or
connecting a model. The dev server binds to loopback and refuses an occupied port.

For a production build:

```bash
cd ui
bun run build
bun run preview
```

The generated `ui/dist/` directory is a static website. It can also be served from
the repository root without Bun at runtime:

```bash
python3 -m http.server 4173 --bind 127.0.0.1 --directory ui/dist
```

Use the same address and browser for your saved study library. Browser storage is
specific to an origin: `localhost`, `127.0.0.1`, and different ports have separate
libraries. Export JSON briefs before changing origins or clearing browser data.

## Research workflow

1. Choose **New study**. Start with a paper, paper plus data, or data plus a question.
   Paths refer to the machine where the Python workflow will run. No files are
   uploaded and no pipeline starts when you save.
2. **My studies** keeps briefs in this browser. Edit them, search them, or export
   a versioned JSON brief for another researcher. **Export readable brief** writes
   Markdown. Importing a brief creates a new local study instead of overwriting one.
3. Export JSON and run it in an existing OnKoLoop Python environment using the
   adapter below. Inspect the input paths and model configuration first.
4. Choose **Load results → Choose JSON file** and open the run's `hypotheses.json`.
5. Search/filter hypotheses, compare source claims and alternatives, and inspect
   the selected hypothesis's analysis contract, suitability gate, and provenance.

Study briefs persist across reloads. Imported result files remain in memory while
switching between the results workspace and the study library; a reload resets
the results workspace to the illustrative example. Original output files remain
the source of truth. Briefs do not become "completed" merely because a result was
opened: this version does not track or associate execution receipts.

## Run an exported brief

The UI itself only needs its JavaScript dependencies. Running the generator needs
Python 3.10+ and the existing OnKoLoop dependencies, installed in your environment:

```bash
# From the repository root, with your Python environment activated:
python -m pip install -e generator/

# Validate paths and inspect the handoff without importing or running the generator:
python ui/run_study.py path/to/study.onkoloop.json \
  --config generator/configs/default.json \
  --out-dir outputs/my-new-study \
  --print-plan

# Run with that same configuration:
python ui/run_study.py path/to/study.onkoloop.json \
  --config generator/configs/default.json \
  --out-dir outputs/my-new-study
```

Use a fresh output directory for every run. Paths in the brief are resolved against
the command's working directory, so run from the repository root or use absolute
input paths. The default configuration uses local Ollama models; configure and
start those separately using the existing OnKoLoop instructions. Optional API
profiles use the providers and credentials configured in your Python environment.
Public literature access follows the brief's explicit boolean setting, which is
off by default; this setting does not turn an API model into a local model.

`run_study.py` validates the brief and input paths and calls the existing
`OnKoLoopRunner.run(workflow="hypothesis")`. The study title and scientific question
travel through the generator's existing `context_note` input, so the question is
not silently discarded. The exact validated brief is recorded in the output
folder as `study_brief.json`. The adapter does not evaluate arbitrary Python or
shell text from the brief and refuses an existing output directory.

This starts hypothesis generation only. It does not run the downstream capability
executor, submit SLURM jobs, or monitor background jobs. Those remain the existing
OnKoLoop workflows. The browser has no execution endpoint.

### Synthetic end-to-end check

The included paper and count matrix are deliberately fabricated software fixtures.
Run without model calls or public retrieval:

```bash
python ui/run_study.py ui/examples/dry-run.onkoloop.json \
  --config generator/configs/mock_dryrun.json \
  --model-profile dry_run \
  --out-dir outputs/ui-smoke-test
```

Load `outputs/ui-smoke-test/hypotheses.json` into the UI. This verifies the real
Python-to-UI output contract. Dry-run output is synthetic, not scientific evidence;
the generator may exclude some mock proposals through its normal comparison gate.

## Data and evidence boundaries

- There is no cloud API, telemetry, external font request, or model connection in
  the browser app. File selection uses the browser File API; results are never
  uploaded to the development server.
- Study briefs (including paths and the question) are stored in localStorage.
  Result contents are not persisted there. Storage errors are visible and an
  export remains available if only in-memory storage is working.
- JSON brief imports are limited to 1 MB; result imports to 10 MB. Invalid files
  show an error and leave the current study/result intact.
- The parser reads the existing generator wrapper: `run_meta`, `hypotheses`, and
  `rejected_hypotheses`. Missing fields remain unrecorded. Rejected proposals are
  counted but stay in the original file for audit; they are not ranked cards.
- Hypotheses, ranking, literature context, and proposed contracts are not computed
  verdicts. No analysis-ready status or statistical evidence is fabricated.

## Tests

```bash
cd ui
bun run test
bun run build
bun run format:check
bunx --bun playwright install chromium
bun run test:e2e

# From the repository root; these adapter tests need only Python's standard library:
python3 -m unittest discover -s ui/tests -p 'test_*.py'
```

The browser suite starts an isolated UI server on port 4175. To test an existing
server instead, set `ONKOLOOP_UI_URL=http://127.0.0.1:4173`. Set
`PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` to use an installed Chrome/Chromium binary.
Tests cover persistence, export/reimport, editing/deletion, malformed imports,
comparison-card selection, evidence context, themes, keyboard dismissal, mobile
layout, and absence of external browser requests during study setup.

## Ownership and future OpenScience integration

All implementation files and dependencies live in this repository. The UI uses
SolidJS, TypeScript, and Vite, with its own theme and SVG icons. It imports no
OpenScience components, SDK, fonts, or internal aliases.

`src/workbench.tsx` owns result review and reports new study drafts through an
`onPlan` callback. `src/app.tsx` supplies the standalone library and browser storage.
`run_study.py` is a small optional bridge to the existing generator; it does not
modify the scientific pipeline. This separation leaves room for a future host
adapter to provide project storage and execution while reusing the review UI.

An OpenScience integration should be proposed separately after this UI is reviewed.
Its team would choose the appropriate project navigation and supported embedding
contract. This repository does not claim that OpenScience currently supports an
installable custom-page plugin, and merging this UI requires no upstream approval.
