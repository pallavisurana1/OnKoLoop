# OnKoLoop UI

Local study planning and hypothesis review. The browser saves study briefs locally and imports
result JSON; it does not execute analyses or upload research files.

## Start

```bash
cd ui
bun install --frozen-lockfile
bun run dev
```

Requires the Bun version in `package.json`. Open http://127.0.0.1:4173.
Use `bun run build` and `bun run preview` for a production build.
Export briefs before clearing browser storage or changing the host/port.

## Run a study

Export a JSON brief, then run from the repository root in the Python environment:

```bash
python3 ui/run_study.py path/to/study.onkoloop.json \
  --config generator/configs/default.json --out-dir outputs/new_study --print-plan
# Remove --print-plan to execute hypothesis generation.
```

Use a new output folder. Brief paths resolve from the working directory; model and retrieval
settings come from the generator configuration. Load the resulting `hypotheses.json` in the UI.
The example in `examples/` is synthetic and uses `generator/configs/mock_dryrun.json`.

New studies enable public literature retrieval by default; uncheck it for offline generation.
The Activity tab displays the enabled/disabled API settings recorded by each run.

Result parsing runs in a background worker; lists show 50 cards per page. The Activity tab
shows recorded stages and missing evidence, plus proposed tests. It does not simulate a live
run or expose private model reasoning. Reviewer summaries appear when included in the file.

## Checks

From `ui/`: `bun run test`, `bun run build`, `bun run format:check`, `bun run test:e2e`.
Browser tests require Playwright Chromium. From the repository root:

```bash
python3 -m unittest discover -s ui/tests -p 'test_*.py'
```
