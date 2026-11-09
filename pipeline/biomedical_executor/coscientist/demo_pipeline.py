"""One command: paper -> hypotheses -> requirements -> provisioning -> evidence.

    python -m biomedical_executor.coscientist.demo_pipeline --sweep-dir <dir> [--backend openrouter]
    python -m biomedical_executor.coscientist.demo_pipeline --hypotheses <json>
    python -m biomedical_executor.coscientist.demo_pipeline --paper <pdf> --model-profile dry_run

Chain:

    paper --> [the hypothesis generator, no internet] --> hypotheses.json
          --> [RequirementsAgent, no data access] --> ResourceRequest
          --> [Provisioner, network] --> staged data + resolved genes
          --> [frozen expression tools] --> structured metrics
          --> [judge over metrics] --> Evidence

The output is a plain-text trace per run (`outputs/demo/run_YYMMDD_HHMM.log`), following the
house convention. Every stage records what it decided and why, so a claim in the trace can be
checked rather than taken on faith: which resources were asked for, which were actually
fetched with what digest, which gene symbols survived resolution, what the numbers were, and
which rule or model produced the verdict.

`--sweep-dir` runs the whole chain once per model directory, which is how the open-weight
comparison is produced: the generator half varies by model, the verification half is
identical for all of them, so differences in the scoreboard are differences in the models.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from .. import instrument
from . import analysis as AN
from . import requirements as RQ
from .provider import Provider
from .provisioner import Provisioner  # noqa: F401  (kept for callers importing it from here)
from .resources import ProvisionManifest, ResourceRequest, TRIAGE_WET_LAB

_RULE = "=" * 78
_SUB = "-" * 78


# The trace writer lives in artifacts.py so the master log and the per-agent artifacts share
# ONE writer. Re-exported here because callers and tests already import Trace from this module.
from .artifacts import RunDir, Trace  # noqa: E402,F401
from .generator import load_hypotheses  # noqa: E402,F401

# NOTE: this module previously carried its own `generate_hypotheses`, built on a signature the generator
# package does not have (`OnKoLoopRunner(paper_path=…)` then `runner.run()`). It raised
# TypeError straight into a bare except, so `--paper` silently produced zero hypotheses and
# looked like a generator failure. `pipeline.generate_hypotheses` was correct all along;
# `generator.generate` now wraps it in the sovereignty guard. The duplicate is deleted.


# ── stage 3, live variant: the real agentic executor writes the code ────────────
_METRICS_MARK = "METRICS_JSON:"

# Open datasets the source paper names, described once per run for Requirements.
_PAPER_DATASETS = ""


def derive_executor_task(req: ResourceRequest, man: ProvisionManifest, brief: str = "") -> str:
    """Build the executor --task from the requirements agent's own analysis plan.

    GENERAL by design: the Coder implements whatever analysis the claim calls for (survival,
    correlation, enrichment, variant effect, expression, …). It is NOT told to run one kind of
    analysis or import one toolkit — the specialization that made every claim collapse to
    tissue-restriction. Tools are OFFERED in a preference order (Galaxy's vetted tools →
    local vetted primitives → its own glue); the agent chooses. The `METRICS_JSON:` line is the
    only fixed contract — structured metrics, so the judge reads a dict, not prose — but WHAT
    metrics it carries is defined by the analysis, not by us.
    """
    genes = sorted(man.genes_resolved) or req.genes
    files = [Path(p).name for p in man.staged_files()]
    # Deterministic grounding: the plan is LLM prose and routinely names files that were never
    # staged (observed live: metadata.csv / bisulfite_coverage.tsv invented for a run whose only
    # data was a GWAS Catalog table — every step then died on FileNotFoundError). Annotate those
    # steps rather than deleting them: the Coder may still salvage an aggregate-scale version
    # from the files that DO exist.
    from .resources import plan_filenames
    staged_lower = {f.lower() for f in files}
    steps = []
    for i, s in enumerate(req.analysis_plan, 1):
        missing = [fn for fn in plan_filenames(s) if fn.lower() not in staged_lower]
        note = (f"  [WARNING: names {', '.join(repr(m) for m in missing)} which "
                f"{'are' if len(missing) > 1 else 'is'} NOT staged — reformulate this step to "
                f"the staged files or declare its claim as a DATA-GAP]") if missing else ""
        steps.append(f"  {i}. {s}{note}")
    plan = "\n".join(steps) or \
        "  (no explicit plan — design the analysis that decides the claim)"
    files_line = (
        f"{', '.join(files)}\nThese are the ONLY files that exist. There is NO network access "
        f"inside the sandbox. A plan step that names any other file must be reformulated to use "
        f"only these files; if its data genuinely is not present, print that claim as a DATA-GAP "
        f"line instead of inventing inputs."
        if files else
        "(none staged — every metric must be derived from the task text alone; anything "
        "requiring data must be declared as a DATA-GAP line, never simulated)")
    gene_line = f"\nGENES (resolved to valid human symbols): {', '.join(genes)}" if genes else ""
    brief_block = (f"""

PROVIDER'S DATA-HANDLING BRIEF (method & data shape only — the Provider prepared this from the \
staged data and the literature; treat it as strong guidance, but you own the plan and may adapt):
{brief.strip()}""" if (brief or "").strip() else "")
    return f"""Implement the computational analysis that decides this scientific claim, then report \
structured metrics. Choose whatever method the claim actually requires — do not assume a \
particular analysis type.

CLAIM: {req.testable_claim or req.statement}{gene_line}{brief_block}

FILES available in your working directory: {files_line}

ANALYSIS PLAN (from the requirements stage — implement this):
{plan}

TOOLS — prefer vetted local skills and primitives over reimplementing:
1. REGISTERED LOCAL SKILLS: use a selected ClawBio skill only when its input contract matches \
the staged files. A skill owns its statistical method, validation, figures, and reproducibility \
bundle; do not reproduce a skill's statistics in generated code. If no registered skill matches, \
continue to the local primitives below.
2. GALAXY for a standard heavy analysis when a self-hosted server is available. Import \
`galaxy_available`, `galaxy_find_tool`, `galaxy_new_history`, `galaxy_stage_file`, and \
`galaxy_run` from `biomedical_tools`. Discover a compatible tool with `galaxy_find_tool` and \
inspect its description/datatypes rather than hard-coding a tool id. Stage a local input to get \
`ds_id`, then pass a Galaxy data parameter as `{{"src": "hda", "id": ds_id}}`. If Galaxy is \
unavailable or no compatible tool is found, continue with a local skill or primitive.
3. LOCAL VETTED PRIMITIVES you may import when they fit the claim (reproducible, no network): \
`from biomedical_tools import parse_vcf, acmg_pipeline, annotate_consequence, query_gnomad, \
kg_resolve_id`  ·  `from expression_tools import gtex_profiles, hpa_profiles, summarize` \
(tissue-specificity)  ·  for DNA-motif/PWM scanning (JASPAR/HOCOMOCO/MEME-format matrices), \
`from Bio import motifs`: `m = motifs.read(open(matrix_path), "jaspar")` (or `"pfm"`/`"transfac"` \
to match the source format) then `pssm = m.pssm` and `pssm.calculate(seq)` / \
`pssm.search(seq, threshold=...)` for per-position scores/hit coordinates — use this rather than \
assuming a FIMO/MOODS binary or a Galaxy MEME-suite tool is available; neither reliably is here. \
Call these; do not reimplement a vetted statistic.
4. YOUR OWN CODE (pandas/numpy/scipy) for the bespoke glue no tool covers — the tertile split, \
the join, the decision rule, the test.

OUTPUT CONTRACT:
- Print a one-line human summary, then EXACTLY one line starting with `{_METRICS_MARK}` followed \
by a compact one-line JSON object.
- The JSON carries whatever metrics DECIDE the claim — you choose the keys, but make them the \
numbers a reviewer would check (effect sizes, p-values, counts, rates, correlations, per-item \
results). Include an `n` (items analysed) and, when meaningful, a per-item mapping. Do not invent \
numbers; every value must come from the data you processed.
- If you summarize a sub-analysis as a criterion/claim (e.g. an `available`/`supported` flag), \
that flag must be conditioned on real data: mark it available/true ONLY if it was computed from \
`n > 0` real analysed items, and include that `n` (e.g. `n_analyzed`) as a field in the SAME \
object as the flag. If the underlying data was empty, mark the criterion unavailable/false — \
never available:true with a statistic (p-value, odds ratio, etc.) computed from zero rows; a \
Fisher/Wilcoxon/etc. test run on an empty or degenerate table is not a real result.
- It must be valid JSON on ONE line.
"""


def build_executor_brief(req: ResourceRequest, hyp: dict, man: ProvisionManifest,
                        llm_fn) -> tuple[str, list[str], str]:
    """Build the Provider's data-handling brief for the Executor.Planner from the REAL staged
    manifest. Returns (brief, stripped_findings, error) — error is "" on success, an
    `{ExceptionType}: {message}` string on failure (brief degrades to "" but never raises).

    Extracted from `process_one`'s STAGE 3 so it is independently testable: this is the exact
    wiring that threads real on-disk file paths into `literature.build_brief`'s `staged_paths`
    (the Task #25 schema-note fix) alongside the existing (name, bytes) memory-safety input.
    """
    if llm_fn is None:
        return "", [], ""
    try:
        from . import literature as LIT
        # staged (name, bytes) so the brief can add a memory-safety directive for a big matrix
        fws = [(i.path.split("/")[-1], int(i.bytes or 0)) for i in man.items
               if i.kind == "dataset" and i.status in ("staged", "cached") and i.path]
        # full on-disk paths so the brief can add each file's REAL columns (Task #25 fix)
        staged_paths = [i.path for i in man.items
                       if i.kind == "dataset" and i.status in ("staged", "cached") and i.path]
        brief, stripped = LIT.build_brief(
            testable_claim=req.testable_claim or str(hyp.get("statement", "")),
            analysis_plan=req.analysis_plan, files=[Path(p).name for p in man.staged_files()],
            genes=list(man.genes_resolved) or req.genes, llm_fn=llm_fn,
            files_with_sizes=fws, staged_paths=staged_paths)
        return brief, stripped, ""
    except Exception as e:
        return "", [], f"{type(e).__name__}: {e}"


_STDOUT_MARK = "[EXECUTOR] ✓"      # the runner's success banner precedes captured stdout
_BLOCK_END = ("[VERIFIER]", "[CODER]", "[EXECUTOR]", "[PLANNER]", "[SYNTHESIZER]",
              "=" * 20, "─" * 20)


def _balanced_json_at(text: str, brace_idx: int) -> Optional[str]:
    """From an opening `{` at `brace_idx`, walk forward counting braces (respecting quoted
    strings) to find its matching `}`. Handles pretty-printed/multi-line JSON that a
    single-line regex cannot — used only as the mode-H fallback tier, below."""
    depth = 0
    in_str = False
    esc = False
    for i in range(brace_idx, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[brace_idx:i + 1]
    return None


def extract_metrics_from_text(text: str) -> tuple[dict, str]:
    """Pull the METRICS_JSON payload out of an executor run log. ({}, reason) on failure.

    Two guards, both learned from a stub rehearsal that failed here, and both preserved by
    every fallback tier below:

    1. **Only look inside captured stdout.** The run log echoes the Coder's PROMPT, and the
       prompt necessarily contains the literal marker (it is the instruction). Searching the
       whole log matches our own instruction text and tries to parse an English sentence.
    2. **Require the marker at line start.** In the prompt the marker appears mid-sentence
       wrapped in backticks; real emitted output starts the line with it. A mid-line
       occurrence (e.g. generated code printing an error message that happens to mention the
       marker) is never treated as a real emission, at any tier.

    Belt and braces on purpose — this is the only channel by which a number escapes generated
    code, and a wrong number here is worse than no number.

    Mode H fallback (Why_Verdicts_Fail.md): TSProm h5 ran the correct real analysis but its
    generated code never satisfied the single-line contract. The one additional thing this
    tier accepts, ADDITIVELY (never relaxing guards 1/2 above): JSON that spans multiple
    lines — a model that pretty-printed its dict (`json.dumps(d, indent=2)`) instead of
    emitting it compact on one line, while still correctly starting the marker line.
    """
    in_stdout = False
    stdout_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if _STDOUT_MARK in line:
            in_stdout = True
            continue
        if in_stdout and any(stripped.startswith(b) for b in _BLOCK_END):
            in_stdout = False
            continue
        if in_stdout:
            stdout_lines.append(line)

    candidate_idxs = [i for i, ln in enumerate(stdout_lines)
                      if ln.strip().startswith(_METRICS_MARK)]
    if not candidate_idxs:
        return {}, (f"generated code never emitted a {_METRICS_MARK} line at the start of a "
                    "line in its stdout")

    last_idx = candidate_idxs[-1]         # most recent emission wins (a retry supersedes one)
    same_line = stdout_lines[last_idx].strip().split(_METRICS_MARK, 1)[1].strip()
    try:
        return json.loads(same_line), ""
    except Exception:
        pass
    import re as _re
    m = _re.search(r"\{.*\}", same_line)
    if m:
        try:
            return json.loads(m.group(0)), ""
        except Exception:
            pass

    # Fallback tier: the marker DID start a line (guard 2 intact), but its JSON was not
    # complete on that one line. Rejoin with the rest of the SAME captured stdout block (guard
    # 1 intact — never look past it) and balance-match braces to handle multi-line JSON.
    rest = "\n".join([same_line] + stdout_lines[last_idx + 1:])
    brace = rest.find("{")
    if brace != -1:
        obj_text = _balanced_json_at(rest, brace)
        if obj_text is not None:
            try:
                return json.loads(obj_text), ""
            except Exception:
                pass
    return {}, f"{_METRICS_MARK} line was not valid JSON: {same_line[:160]}"


def _extract_metrics_from_log(log_path: Path) -> tuple[dict, str]:
    try:
        return extract_metrics_from_text(log_path.read_text(errors="replace"))
    except Exception as e:
        return {}, f"could not read run log: {type(e).__name__}"


def _method_policy() -> str:
    """The validated BIOEXEC_METHOD_POLICY value. Checked at entry AND at use, so a typo
    fails before Requirements/Provisioning have been paid for, not on hypothesis 1's stage 3."""
    policy = os.environ.get("BIOEXEC_METHOD_POLICY", "hybrid").strip().lower()
    if policy not in {"validated", "hybrid", "agentic"}:
        raise ValueError("BIOEXEC_METHOD_POLICY must be validated, hybrid, or agentic")
    return policy


def _dataset_contract_mismatch(hyp: dict, man: ProvisionManifest) -> tuple[str, dict]:
    """Check staged artifact schemas against the hypothesis's analysis contract.

    This is modality-driven rather than paper-, disease-, or dataset-specific.  It runs only
    when the generator supplied a typed contract and the Provider still reports named gaps;
    otherwise the bounded executor remains free to handle novel data types.  The check reads
    filenames, formats, and columns only--never measurements.
    """
    contract = hyp.get("analysis_contract") or {}
    if not isinstance(contract, dict) or not contract.get("required_modalities"):
        return "", {}
    if not man.unmet_items():
        return "", {}

    from .artifact_probe import probe_artifact
    summaries = []
    for path_text in man.staged_files():
        path = Path(path_text)
        if not path.is_file():
            summaries.append(f"{path.name}: directory")
            continue
        probe = probe_artifact(path)
        summaries.append(
            f"{path.name}: format={probe.format}; columns={','.join(probe.columns)}; "
            f"member={probe.member}; inspected={probe.inspected}")
    try:
        try:
            from onko_loop.dataset_suitability import assess
        except ModuleNotFoundError:
            # Source-checkout execution does not necessarily put generator/ on
            # PYTHONPATH.  The namespaced import reaches the same module without
            # making the gate depend on which entry point launched the pipeline.
            from generator.onko_loop.dataset_suitability import assess
        suitability = assess(contract, "\n".join(summaries), llm=None)
    except (ImportError, ModuleNotFoundError):
        # The generator package is optional for some pipeline-only installations.  Absence of
        # the checker must not become a new silent hard failure.
        return "", {}
    if suitability.get("status") not in {"unsuitable", "partial"}:
        return "", suitability
    missing = list(suitability.get("missing_modalities") or [])
    missing += list(suitability.get("missing_metadata") or [])
    reason = ("The staged artifacts do not satisfy this hypothesis's typed analysis contract"
              + (f"; missing: {', '.join(map(str, missing))}" if missing else "")
              + ". Required companion data remain unmet, so numeric output from a generic "
                "executor would not constitute a valid test.")
    return reason, suitability


def run_executor_stage(req: ResourceRequest, man: ProvisionManifest, trace: Trace,
                       model: Optional[str], timeout: float, max_code_retries: int,
                       inputs=None, log_path: Optional[Path] = None,
                       brief: str = "") -> tuple[dict, str, str]:
    """Run the REAL Planner->Coder->Executor->Synthesizer loop. Returns (metrics, log_ref, err).

    `brief` is the Provider's answer-stripped data-handling brief (method + data shape only) —
    strong guidance the Planner may use; the Executor still owns the plan (one-way).
    """
    import asyncio
    from ..loop import runner as _runner

    # Defensive boundary: callers from older mode code may still pass a registry key. Resolve
    # it here before Academy launches Planner/Coder/Synthesizer, so Ollama never receives the
    # human-facing key instead of the actual model tag.
    if model:
        try:
            from ..loop import llm as _llm
            model = _llm.resolve_spec(model=model).model
        except Exception:
            pass

    task = derive_executor_task(req, man, brief=brief)
    files = list(inputs.files) if inputs is not None else [Path(p) for p in man.staged_files()]
    sys_path = list(inputs.sys_path) if inputs is not None else []
    libraries = list(inputs.libraries) if inputs is not None else []
    trace(f"    handing {len(files)} staged file(s) to the executor: "
          f"{', '.join(f.name for f in files)}")
    if sys_path:
        trace(f"    sandbox PYTHONPATH += {', '.join(sys_path)}")
    if libraries:
        trace(f"    libraries guaranteed importable: {', '.join(libraries)}")
    trace(f"    max_code_retries={max_code_retries}  timeout={timeout}s  "
          f"model={model or '(stub)'}")
    trace("")
    # A Ralph-style outer loop starts a fresh Planner/Coder context when the *whole*
    # generated analysis missed its evidence contract.  The runner still owns its
    # tighter code/stderr retries within each round.  This durable journal makes a
    # failed analysis diagnosable and restartable without treating a model's prose
    # as proof that it finished.
    from .ralph import Journal, journal_path_for_log, rounds_from_environment, validate_metrics
    max_rounds = rounds_from_environment()
    if log_path is None:
        # A caller without a RunDir (run=None) previously crashed here: journal_path_for_log
        # refuses None by design. Auto-name the log so the journal stays run-local.
        log_path = _runner._log_path()
    journal_path = journal_path_for_log(log_path)
    journal = Journal(journal_path, task=task, model=model, max_rounds=max_rounds)
    trace(f"    [RALPH] bounded evidence loop: {max_rounds} fresh round(s); journal={journal_path}")

    original_log: Optional[Path] = None
    last_error = ""
    zero_checked = False
    for round_number in range(1, max_rounds + 1):
        round_log_path = log_path
        if log_path is not None and round_number > 1:
            round_log_path = log_path.with_name(log_path.stem + f"_ralph{round_number}" + log_path.suffix)
        round_task = task
        if last_error:
            round_task += (
                "\n\nRALPH RECOVERY CONTEXT — a prior fresh execution did not produce "
                f"reviewable evidence: {last_error}. Keep the scientific method and input "
                "files fixed. Inspect the prior failure, repair only the faulty code or output "
                "discipline, then emit a real METRICS_JSON object containing numeric 'n'.")
        try:
        # Planning stays ON. Decomposition is the point: a model that cannot do a hard task in
        # one shot can often do several easy ones. Skipping the Planner was a band-aid over a
        # real defect — steps had no way to pass data — which is now fixed properly by a
        # workspace shared across the whole run (loop/agents.py `_run_code_local`).
            current_log = asyncio.run(_runner.run(round_task, files=files, model=model, timeout=timeout,
                                                   max_code_retries=max_code_retries, local=True,
                                                   sys_path=sys_path or None, log_path=round_log_path,
                                                   libraries=libraries or None))
        except Exception as e:
            last_error = f"executor raised {type(e).__name__}: {e}"
            journal.record(number=round_number, log_path=round_log_path or journal_path,
                           error=last_error, metrics={})
            trace(f"    [RALPH] round {round_number}/{max_rounds} failed to start: {last_error}")
            continue

        if original_log is None:
            original_log = current_log
        try:
            for line in current_log.read_text(errors="replace").splitlines():
                trace(f"    | {line}")
        except Exception:
            pass
        metrics, parse_error = _extract_metrics_from_log(current_log)
        validation_error = parse_error or validate_metrics(metrics)
        journal.record(number=round_number, log_path=current_log, error=validation_error, metrics=metrics)
        if not validation_error and metrics.get("n") == 0 and not zero_checked \
                and round_number < max_rounds:
            # An analysis that used no data is usually a matching or parsing slip. Ask once;
            # a genuine zero is accepted on the next round.
            zero_checked = True
            last_error = ("the analysis reported n=0, so it used no samples or records. Inspect the "
                          "input files directly (headers, identifiers, sample names) and check whether "
                          "the matching or filtering logic missed usable data. If zero is genuinely "
                          "correct, report n=0 again and say why")
            trace(f"    [RALPH] round {round_number}/{max_rounds} reported n=0; asking for one re-check")
            continue
        if not validation_error:
            journal.finish(complete=True, reason="evidence_contract_satisfied")
            trace(f"    [RALPH] round {round_number}/{max_rounds} accepted: evidence contract satisfied")
            return metrics, str(current_log), ""

        last_error = validation_error
        trace(f"    [RALPH] round {round_number}/{max_rounds} not accepted: {validation_error[:180]}")

    journal.finish(complete=False, reason="evidence_contract_not_satisfied")
    return {}, str(original_log or journal_path), last_error or "executor produced no usable metrics"


# ── per-hypothesis chain ────────────────────────────────────────────────────────
def _write_req_artifact(run, rank: int, hyp: dict, req: ResourceRequest, guard: str) -> None:
    """Agent 2's traceable artifact: what this hypothesis needs, and how that was decided."""
    if run is None:
        return
    from . import artifacts as ART
    t = run.trace("req", rank)
    ART.header(t, f"REQUIREMENTS h{rank}", {
        "hypothesis": str(hyp.get("id", ""))[:8] or f"h{rank}",
        "decided by": req.decided_by,
        "network guard": guard,
        "triage": req.triage,
    })
    t("")
    t("CLAIM UNDER ANALYSIS")
    t(f"  {req.statement[:400]}")
    t("")
    t("TESTABLE SUB-CLAIM")
    t(f"  {req.testable_claim or '(none isolated — not computationally decidable)'}")
    t("")
    t("RATIONALE")
    t(f"  {req.rationale}")

    t("")
    t("CANDIDATE GENES (proposed offline; the Provisioner adjudicates them)")
    t(f"  {', '.join(req.genes) if req.genes else '(none found)'}")

    t("")
    t("BIOKNOWLEDGE GROUNDING")
    if req.kb_notes:
        for note in req.kb_notes:
            t(f"  {note}")
    else:
        t("  (no notes recorded)")
    if req.genes_kb_confirmed:
        t(f"  KG-confirmed (a hint only — Ensembl adjudicates): "
          f"{', '.join(req.genes_kb_confirmed)}")

    t("")
    t("RESOURCES REQUESTED")
    if not req.items:
        t("  (none)")
    for it in req.items:
        mark = "" if it.in_catalog else "   <- NOT IN CATALOG (no resolver exists)"
        t(f"  - [{it.kind}] {it.id}{mark}")
        if it.why:
            t(f"      why: {it.why}")

    t("")
    t("ANALYSIS PLAN (this is what the executor will be asked to implement)")
    for i, step in enumerate(req.analysis_plan, 1):
        t(f"  {i}. {step}")
    if not req.analysis_plan:
        t("  (none)")

    # HYP-18: per-item triage — which proposed actions are runnable, and which need a bench.
    if req.triaged_items:
        t("")
        t("PER-ITEM TRIAGE (executability judged per action, not per field)")
        for ti in req.triaged_items:
            t(f"  [{ti.triage}] ({ti.field}) {ti.text[:140]}")
            if ti.reason:
                t(f"      {ti.reason}")
        not_testable = req.untestable_items()
        if not_testable:
            t("")
            t("  WHAT WE COULD NOT TEST (needs a bench, not a cluster):")
            for ti in not_testable:
                t(f"    - {ti.text[:160]}")

    # HYP-19: data-sufficiency routing (Paper+Data / Data+Prompt only).
    if req.data_sufficiency:
        t("")
        t("DATA SUFFICIENCY (provided-data routing)")
        t(f"  decision : {req.data_sufficiency}")
        if req.data_gap:
            t(f"  data gap : {req.data_gap}")
        if req.reuses:
            t(f"  reuses   : {', '.join(req.reuses)}")
    t.flush()
    run.write_json("req", rank, req.to_dict())
    run.record(rank, "req", t.path)


def _write_prov_artifact(run, rank: int, man: ProvisionManifest) -> None:
    """Agent 3's traceable artifact: what was actually fetched, with provenance to check."""
    if run is None:
        return
    from . import artifacts as ART
    t = run.trace("prov", rank)
    ART.header(t, f"PROVISIONING h{rank}", {
        "started": man.started_at,
        "finished": man.finished_at,
        "stage dir": man.stage_dir,
        "lib dir": man.lib_dir,
        "complete": man.ok,
        "total bytes": f"{man.total_bytes():,}",
    })
    t("")
    t("ITEMS")
    for i in man.items:
        size = f"{i.bytes:,}B" if i.bytes else "-"
        t(f"  {i.status:8s} {i.kind:8s} {i.id}")
        t(f"           {size:>14s}  tier={i.tier or '-'}  {i.elapsed_s:.2f}s")
        if i.sha256:
            t(f"           sha256={i.sha256}")
        if i.url:
            t(f"           url={i.url}")
        if i.detail:
            t(f"           {i.detail}")
    if man.discovery:
        t("")
        t("BROWSING (the PROVIDER went and looked for what the catalog lacked)")
        for d in man.discovery:
            mark = "FOUND" if d.get("found") else "not found"
            t(f"  [{mark}] {d.get('requirement','')[:90]}")
            for s in d.get("steps", []):
                t(f"      {s.get('n')}. {s.get('action','?'):9s} {s.get('status',''):8s} "
                  f"{(s.get('url') or '')[:78]}")
                if s.get("reasoning"):
                    t(f"           why: {s['reasoning'][:100]}")
            if d.get("found"):
                t(f"      -> {d.get('bytes',0):,} bytes  sha256={d.get('sha256','')[:16]}")
            else:
                t(f"      -> {d.get('reason','')[:130]}")

    t("")
    t("GENE ADJUDICATION (Ensembl / OptimusKG are the authority; the agent only proposed)")
    for sym, gid in sorted(man.genes_resolved.items()):
        t(f"  resolved  {sym:12s} {gid}")
    for sym in man.genes_rejected:
        t(f"  REJECTED  {sym:12s} (not a gene)")
    for sym in getattr(man, "genes_unresolved", []):
        t(f"  UNVERIFIED {sym:11s} (no database match; not used)")
    if not man.genes_resolved and not man.genes_rejected \
            and not getattr(man, "genes_unresolved", []):
        t("  (no candidates submitted)")
    t.flush()
    run.write_json("prov", rank, man.to_dict())
    run.record(rank, "prov", t.path)


def _produced_by() -> str:
    """Who wrote the analysis code — read from the live backend, not passed around.

    Returns the stub provenance string when the rehearsal backend is active so a $0 run can
    never be mistaken for a model run, in the trace or in any downstream artifact.
    """
    import os as _os
    from ..loop import llm as _llm
    try:
        # Resolve the effective executor model through the registry. Reading only the legacy
        # env vars labels a registry-default OpenRouter run as a stub whenever .env is absent.
        spec = _llm.resolve_spec(role="executor")
        if spec.backend == "stub":
            return _llm.STUB_PROVENANCE
        return f"generated code (agentic executor, {spec.model})"
    except Exception:
        # Keep provenance available even when a malformed deployment config prevents registry
        # resolution; execution will still fail loudly later when it attempts the model call.
        if _os.environ.get("EXECUTOR_LLM_BACKEND", "stub").lower() == "stub":
            return _llm.STUB_PROVENANCE
        model = _os.environ.get("EXECUTOR_LLM") or "(default model)"
        return f"generated code (agentic executor, {model})"


# The only provenance strings a metrics payload may assert about itself. Everything else —
# including anything a generated-code payload happens to contain — is stamped by the live
# backend via _produced_by(), so codegen output can never claim to be a validated adapter.
_VALIDATED_PROVENANCE = {"local_python", "clawbio",
                         "validated_gwas_catalog_audit"}


def _normalize_executor_metrics(raw: dict, man: ProvisionManifest) -> dict[str, Any]:
    """Wrap generated-code metrics for the judge, preserving whatever shape the analysis emitted.

    Two cases, both carried: (1) if the codegen produced the EXPRESSION shape (per_gene / tau /
    n_tissue_restricted), reshape it into `sources.gtex` so the tau-aware deterministic rule still
    applies. (2) ALWAYS carry the raw analysis-defined keys through at top level, so a GENERAL
    analysis (survival, correlation, …) reaches the general judge with its real numbers intact.
    Nothing is invented to fill a gap — a missing field is simply absent.
    """
    out: dict[str, Any] = {
        "genes_requested": list(man.genes_resolved),
        "genes_resolved": man.genes_resolved,
        "genes_rejected": man.genes_rejected,
        "unmet_resources": [i.id for i in man.unmet_items()],
        # Provenance travels WITH the numbers, not just in a header a reader may skip. A
        # rehearsal-stub run and a real model run produce identically-shaped metrics; this
        # field is the only thing distinguishing them downstream. When the analysis bundle
        # carries its OWN provenance from a VALIDATED adapter, that string wins — the
        # LLM-backend default previously overwrote it here and misattributed validated
        # PyDESeq2 runs to generated code. Allowlisted only: this function also normalizes
        # generated-code output, and an untrusted payload must not be able to forge the
        # validated (or rehearsal-stub) provenance stamp the scoreboard's detector relies on.
        "produced_by": (str(raw.get("produced_by"))
                        if isinstance(raw, dict) and raw.get("produced_by") in
                        _VALIDATED_PROVENANCE else _produced_by()),
    }
    # (1) expression special case — only when the codegen actually emitted that shape.
    is_expression = bool(raw.get("per_gene")) or raw.get("n_tissue_restricted") is not None \
        or raw.get("mean_tau") is not None
    if is_expression:
        normalized_pg = {}
        for g, p in (raw.get("per_gene") or {}).items():
            if isinstance(p, dict):
                normalized_pg[g] = {"tau": p.get("tau"),
                                    "classification": p.get("classification") or p.get("class"),
                                    "max_tissue": p.get("max_tissue"),
                                    "max_tpm": p.get("max_tpm"),
                                    "found": True,
                                    "testis_restricted": p.get("testis_restricted")}
        gtex = {k: raw.get(k) for k in ("n_found", "n_tissue_restricted", "n_ubiquitous",
                                        "n_testis_restricted", "mean_tau")}
        gtex["n_requested"] = len(man.genes_resolved) or gtex.get("n_found") or 0
        gtex["per_gene"] = normalized_pg
        out["sources"] = {"gtex": gtex}
        if raw.get("agreement_rate") is not None:
            out["concordance"] = {"agreement_rate": raw["agreement_rate"],
                                  "n_agree": raw.get("n_agree"),
                                  "n_comparable": raw.get("n_comparable")}
    # (2) general: carry the analysis-defined metric keys through verbatim (minus the ones we
    # already mapped into the expression shape, so they are not duplicated).
    _expr_keys = {"per_gene", "n_found", "n_tissue_restricted", "n_ubiquitous",
                  "n_testis_restricted", "mean_tau", "agreement_rate", "n_agree", "n_comparable"}
    for k, v in raw.items():
        if k in out or (is_expression and k in _expr_keys):
            continue
        out[k] = v
    return out


def _local_de_inputs(man: ProvisionManifest) -> tuple[Optional[Path], Optional[Path]]:
    """Find expression + clinical inputs without relying on a filename convention."""
    # Prefer the user's explicitly supplied matrix over a broader Provider mirror.  A LUAD
    # request may legitimately stage a pan-cancer/Xena reference as well; choosing the first
    # expression-looking file made the adapter select a 19k-sample GTEx/TCGA matrix instead of
    # the user's LUAD matrix.
    items = [i for i in man.items
             if i.kind == "dataset" and i.path and i.status in ("staged", "cached")]
    datasets = [i for i in sorted(items, key=lambda x: (0 if x.tier == "user" else 1,
                                                        0 if "luad" in Path(x.path).name.lower() else 1,
                                                        -int(x.bytes or 0))) ]
    clinical, expression = None, None
    for item in datasets:
        path = Path(item.path)
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                header = fh.readline().lower()
        except OSError:
            continue
        columns = [column.strip().lower() for column in header.rstrip("\r\n").split("\t")]
        if "sample_barcode" in columns and "sample_type" in columns:
            clinical = path
        # A tabular file is not automatically an expression matrix. This previously treated a
        # GWAS association table (relation, PMID, rsid, p-value, ...) as expression and routed a
        # variant-analysis hypothesis into PyDESeq2. Require a gene-like row identifier plus
        # multiple sample columns before the specialised DE adapter may claim the file.
        # "ensembl_id" is the UCSC Xena / toy-fixture header and is exactly what
        # local_de.run reads (usecols keyed on "Ensembl_ID"); rejecting it here silently
        # routed valid matrices to the generic executor.
        elif (len(columns) >= 3 and columns[0] in
              {"gene_id", "gene", "geneid", "ensembl_gene_id", "ensembl_id", "name"}
              and expression is None):
            expression = path
    return expression, clinical


def _run_local_de_adapter(req: ResourceRequest, man: ProvisionManifest, *, out_dir: Path,
                          trace: Trace, kb=None) -> Optional[dict[str, Any]]:
    """Private-data DE route: local or ClawBio executor runs on the local filesystem only.

    Set ``BIOEXEC_ANALYSIS_BACKEND=local`` to select it. Requirements remains agentic (the
    model specifies the contrast/design); execution is deliberately a versioned, validated
    Python backend rather than an LLM improvising count transforms or statistical models.
    """
    backend = os.environ.get("BIOEXEC_ANALYSIS_BACKEND", "").strip().lower()
    if backend not in {"local", "clawbio"}:
        return None
    from .analysis_contract import from_requirements
    spec = from_requirements(statement=req.statement, claim=req.testable_claim,
                             plan=req.analysis_plan, analysis_spec=req.analysis_spec)
    from .capabilities import select
    selection = select(spec, os.environ.get("BIOEXEC_ANALYSIS_BACKEND", ""))
    trace(f"    [CAPABILITY] kind={selection.kind}; executor={selection.executor}; "
          f"route={selection.status}")
    if not spec.is_differential_expression:
        return None
    matrix, clinical = _local_de_inputs(man)
    if matrix is None or clinical is None:
        trace("    [CAPABILITY] rejected local DE: the staged inputs do not satisfy the "
              "count-matrix + sample-metadata contract; routing to generic executor")
        # A planner label alone cannot force an incompatible specialised tool. Returning None
        # hands the request to bounded generic codegen, which can inspect the actual GWAS table.
        return None
    if backend == "clawbio":
        from . import clawbio_de as executor
        trace("    [CLAWBIO] planner selected differential expression; using ClawBio RNA-seq skill")
    else:
        from . import local_de as executor
        trace("    [LOCAL-DE] planner selected differential expression; running Python/PyDESeq2 locally")
    contrast = spec.contrast or ("Primary Tumor", "Solid Tissue Normal")
    stage = executor.run(matrix, clinical, out_dir=out_dir / "local_de", factor=spec.factor or "sample_type",
                         contrast=contrast, log=trace)
    payload = stage.to_dict()
    # Post-DE annotation/enrichment uses local OptimusKG plus a verified local gene-set resource.
    # only. It is deliberately after the test, so neither annotation nor pathways can affect
    # filtering, the DE model, or the verdict statistic.
    try:
        from .pathway_analysis import annotate_and_enrich
        result_path = (payload.get("outputs") or {}).get("DESeq2 results")
        if result_path:
            pathway = annotate_and_enrich(result_path, kb=kb, out_dir=out_dir / "local_de")
            payload["pathway_analysis"] = pathway
            payload["outputs"]["annotated DE results"] = pathway["annotation"]["table"]
            for direction, info in (pathway.get("directions") or {}).items():
                if info.get("table"):
                    payload["outputs"][f"pathways {direction}"] = info["table"]
            trace("    [LOCAL-DE] annotation: "
                  f"{pathway.get('annotation', {}).get('mapped_gene_symbols', 0):,} Ensembl IDs mapped to KG symbols")
            resource = pathway.get("pathway_resource") or {}
            if resource.get("status") == "available":
                trace("    [LOCAL-DE] pathways: verified local gene-set resource selected; enrichment run separately for up/down genes")
            else:
                trace(f"    [LOCAL-DE] pathways unavailable: {resource.get('reason', 'no verified local gene-set resource')}")
    except Exception as exc:
        # The DE result is valid even if an optional interpretation layer fails; make it visible.
        payload["pathway_analysis"] = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
        trace(f"    [LOCAL-DE] annotation/pathways skipped: {type(exc).__name__}: {exc}")
    payload.update({"analysis_kind": spec.kind, "capability_selection": selection.to_dict(),
                    "produced_by": "clawbio" if backend == "clawbio" else "local_python",
                    "n": int(stage.n_genes or 0)})
    return payload


def _report_evidence_context(kb, man: ProvisionManifest, *, concepts: str = "", offline: bool = False) -> dict[str, Any]:
    """Compact, provenance-bearing context for interpretation and reporting.

    OptimusKG information is a biological *prior*, never an input to the DE statistic or
    verdict.  Lake entries are reported only when the Provider actually staged/verified them.
    This makes the final agent useful without turning an entire lake catalog into evidence.
    """
    genes: list[dict[str, Any]] = []
    for item in (man.gene_resolution or [])[:20]:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol") or item.get("proposed") or "")
        ensembl = str(item.get("ensembl_id") or "")
        row: dict[str, Any] = {"proposed": item.get("proposed", ""), "symbol": symbol,
                                "ensembl_id": ensembl, "resolution_status": item.get("status", "")}
        if kb is not None and getattr(kb, "available", lambda: False)() and symbol:
            node = kb.describe(symbol) or {}
            kg_id = str(node.get("id") or "")
            row["optimuskg_node"] = bool(node)
            row["optimuskg_id"] = kg_id
            row["ensembl_matches_optimuskg"] = bool(ensembl and kg_id and ensembl == kg_id)
            row["category"] = node.get("category") or node.get("type") or ""
            row["relationships"] = [e.render() for e in kb.neighbors(symbol, limit=4)]
        genes.append(row)
    lake_items = [{"id": i.id, "status": i.status, "tier": i.tier, "bytes": i.bytes,
                   "detail": i.detail, "path": i.path}
                  for i in man.items if i.kind == "dataset" and i.status in ("staged", "cached", "present")]
    harmonizome = {"available": False, "associations": [],
                   "note": "Processed gene-attribute priors; excluded from statistical verdicts."}
    try:
        from .harmonizome import HarmonizomeStore, online_fallback_enabled
        store = HarmonizomeStore()
        symbols = [s for s in (g.get("symbol") or g.get("proposed") for g in genes) if s]
        harmonizome["available"] = store.available()
        harmonizome["summary"] = store.summary()
        harmonizome["associations"] = store.query_genes(
            symbols, limit_per_gene=6, concepts=concepts)
        harmonizome["path"] = "local" if harmonizome["associations"] else "none"
        if not offline and not harmonizome["associations"] and online_fallback_enabled():
            online = store.query_genes_online(symbols, limit_per_gene=6)
            harmonizome["online_errors"] = getattr(store, "last_online_errors", [])
            if online:
                harmonizome["associations"] = online
                harmonizome["path"] = "online_fallback"
                harmonizome["note"] += (" Rows retrieved from the public Harmonizome API "
                                        "(local index had no answer).")
        if not symbols:
            harmonizome["path"] = "skipped_no_genes"
    except Exception as exc:
        harmonizome["error"] = f"{type(exc).__name__}: {exc}"
        harmonizome["path"] = "error"
    return {"optimuskg_prior": {"available": bool(kb is not None and getattr(kb, "available", lambda: False)()),
                                  "genes": genes,
                                  "note": "Local OptimusKG context is prior knowledge; excluded from statistical testing and verdicts."},
            "biomni_lake": {"selected_resources": lake_items, "lake_hits": man.lake_hits,
                             "note": "Only Provider-selected, staged resources are listed; catalog entries not used in this run are not evidence."},
            "harmonizome_prior": harmonizome}


def process_one(hyp: dict, prov: Provisioner, trace: Trace, idx: int, total: int,
                llm_fn: Optional[Callable[[str], str]] = None,
                execute: bool = False, exec_model: Optional[str] = None,
                exec_timeout: float = 180.0, max_code_retries: int = 3,
                run=None, central_claim: str = "",
                sibling_statements: Optional[list[str]] = None,
                data_inventory: str = "", step1_result: str = "", user_prompt: str = "", kb=None,
                source_paper=None, offline: bool = False) -> dict[str, Any]:
    hid = str(hyp.get("id", ""))[:8] or f"h{idx}"
    trace("")
    trace(f"[{idx}/{total}] HYPOTHESIS {hid}   agent={hyp.get('agent', '?')}   "
          f"score={hyp.get('overall_score', '?')}")
    trace(f"  statement: {str(hyp.get('statement', ''))[:200]}")

    # -- stage 1: requirements, with no data access ---------------------------
    # Requirements now sees the surrounding context (§5, HYP-19): the parent claim it descends
    # from and the sibling hypotheses (so it does not re-request the same data). Data inventory
    # is empty in paper-only mode — modes 2/3 will populate it (HYP-25/26/27).
    own = str(hyp.get("statement", ""))
    context = RQ.RequirementsContext(
        central_claim=central_claim,
        user_instructions=user_prompt,
        step1_result=step1_result,
        sibling_statements=[s for s in (sibling_statements or []) if s and s != own],
        data_inventory=data_inventory,
        paper_datasets=_PAPER_DATASETS)
    trace("")
    trace("  -- STAGE 1  REQUIREMENTS AGENT (reasoning only, data access blocked) " + "-" * 8)
    try:
        with instrument.timed("requirements", hyp=idx):
            req, guard = RQ.analyze(hyp, llm_fn=llm_fn, context=context, kb=kb)
    except Exception as e:
        # Requirements is LLM-mandatory and RAISES on an unusable model reply (empty/non-JSON) —
        # which is right (never silently fall back to rules). But it must fail for THIS hypothesis
        # only, not crash the whole batch: a flaky 120B payload on hypothesis 3 should not lose the
        # verdicts already earned on 1-2 or block 4-5. Record it and move on.
        trace(f"    -> REQUIREMENTS FAILED: {type(e).__name__}: {str(e)[:200]}")
        trace("       Recorded for this hypothesis; the run continues with the rest.")
        return {"id": hid, "statement": str(hyp.get("statement", "")),
                "agent": str(hyp.get("agent", "")), "overall_score": hyp.get("overall_score"),
                "status": "requirements_failed", "error": f"{type(e).__name__}: {str(e)[:200]}",
                "stance": hyp.get("stance") or {}}
    trace(f"    network guard  : {guard}")
    trace(f"    decided by     : {req.decided_by}")
    trace(f"    triage         : {req.triage}")
    trace(f"    rationale      : {req.rationale[:220]}")
    if req.testable_claim:
        trace(f"    testable claim : {req.testable_claim[:220]}")
    if req.genes:
        trace(f"    candidate genes: {', '.join(req.genes)}")
    if req.items:
        trace("    resources requested:")
        for it in req.items:
            mark = "" if it.in_catalog else "   <- NOT IN CATALOG"
            trace(f"      - {it.id} [{it.kind}]{mark}")
    if req.analysis_plan:
        trace("    analysis plan:")
        for i, step in enumerate(req.analysis_plan, 1):
            trace(f"      {i}. {step[:160]}")
    if req.analysis_spec:
        trace(f"    analysis spec  : {json.dumps(req.analysis_spec, sort_keys=True)[:500]}")

    # Requirements sees only a schema inventory and may still ask for files whose names are
    # plainly listed there. For the supported bulk-RNA DE contract, resolve that bookkeeping
    # deterministically: a supplied count matrix plus supplied sample_type metadata is enough
    # to execute, so do not describe the run as waiting for data it already has.
    inv_lower = data_inventory.lower()
    spec_kind = str((req.analysis_spec or {}).get("kind", "")).lower()
    has_counts = "star_counts" in inv_lower or "count matrix" in inv_lower
    has_clinical = ("clinical" in inv_lower and
                    ("sample_type" in inv_lower or "biospecimen" in inv_lower))
    if spec_kind == "differential_expression" and has_counts and has_clinical:
        req.data_sufficiency = "provided_data_sufficient"
        req.data_gap = ""

    result: dict[str, Any] = {"id": hid, "statement": str(hyp.get("statement", "")),
                              "agent": str(hyp.get("agent", "")),
                              "overall_score": hyp.get("overall_score"),
                              "triage": req.triage, "decided_by": req.decided_by,
                              "guard": guard, "status": "not_tested",
                              "genes_requested": req.genes,
                              # For the report (HYP-28): the stance axis, the caveats to state,
                              # and the action items that genuinely need a bench.
                              "stance": hyp.get("stance") or {},
                              "testable_claim": req.testable_claim,
                              "rejection_risks": list(hyp.get("rejection_risks") or []),
                              "assumptions": list(hyp.get("assumptions") or []),
                              "untestable_items": [t.to_dict() for t in req.untestable_items()],
                              "future_directions": list(hyp.get("future_directions") or []),
                              # HYP-26: the per-hypothesis data route, recorded so the report can
                              # say whether the user's data sufficed or a gap was fetched.
                              "data_sufficiency": req.data_sufficiency,
                              "data_gap": req.data_gap,
                              # Report stage completion from explicit events, never by
                              # interpreting result labels or the presence of a log path.
                              "execution_trace": {"analysis_attempted": False,
                                                  "metrics_emitted": False,
                                                  "verdict_completed": False}}
    if data_inventory and req.data_sufficiency:
        route = ("used the provided data directly (no fetch)"
                 if req.data_sufficiency == "provided_data_sufficient"
                 else f"needs more data: {req.data_gap[:120]}")
        trace(f"    data routing   : {req.data_sufficiency} — {route}")

    _write_req_artifact(run, idx, hyp, req, guard)

    if req.triage == TRIAGE_WET_LAB:
        trace("")
        trace("    -> NOT COMPUTATIONALLY TESTABLE. No verdict attempted.")
        trace("       This is a real answer: the claim needs a bench, not a cluster.")
        result["status"] = "not_testable"
        if run is not None:
            run.set_status(idx, "not_testable")
        return result

    # -- stage 2: provisioning ------------------------------------------------
    trace("")
    trace("  -- STAGE 2  PROVISIONER (the only agent with network access) " + "-" * 15)
    with instrument.timed("provider", hyp=idx):
        man: ProvisionManifest = prov.provision(req)
    for it in man.items:
        size = f"{it.bytes:,}B" if it.bytes else "-"
        extra = f" sha256={it.sha256[:12]}" if it.sha256 else ""
        trace(f"    {it.status:8s} {it.id:24.24s} {it.kind:8s} {size:>12s} "
              f"tier={it.tier or '-':3s} {it.elapsed_s:>6.2f}s{extra}")
        if it.detail:
            trace(f"             {it.detail[:150]}")
    trace(f"    genes resolved : {len(man.genes_resolved)}/{len(req.genes)} "
          f"-> {', '.join(sorted(man.genes_resolved)) or 'none'}")
    if man.genes_rejected:
        trace(f"    genes rejected : {', '.join(man.genes_rejected)} (not genes)")
    if getattr(man, "genes_unresolved", []):
        trace(f"    genes unverified: {', '.join(man.genes_unresolved)} (no database match)")
    trace(f"    provisioning ok: {man.ok}   staged {man.total_bytes():,} bytes total")
    _write_prov_artifact(run, idx, man)
    result.update({"genes_resolved": list(man.genes_resolved),
                   "genes_rejected": man.genes_rejected,
                   "genes_unresolved": getattr(man, "genes_unresolved", []),
                   "bytes": man.total_bytes(),
                   # Keyed by resource id so the summarizer can union across hypotheses. The
                   # mirror is SHARED: summing per-hypothesis totals would report three
                   # downloads of the same 12 MB as 36 MB of traffic.
                   "staged": {i.id: {"bytes": i.bytes, "status": i.status, "tier": i.tier}
                              for i in man.items if i.kind == "dataset" and i.bytes},
                   "unmet": [i.id for i in man.unmet_items()]})
    evidence_context = _report_evidence_context(
        kb, man, concepts=f"{hyp.get('statement', '')} {hyp.get('mechanism', '')}", offline=offline)
    result["evidence_context"] = evidence_context

    if not man.ok:
        trace("    -> provisioning incomplete; no analysis attempted")
        result["status"] = "provision_failed"
        return result

    # -- stage 3: analysis — generated code, or frozen tools ------------------
    trace("")
    # Standard differential expression is executed by the selected validated local skill. This
    # keeps the agent responsible for choosing the analysis while preventing it from re-inventing
    # sample grouping, count transforms, and the statistical model in generated code.
    analysis_out = run.analysis_dir(idx) if run is not None else Path("outputs")
    method_policy = _method_policy()
    result["method_policy"] = method_policy
    trace(f"    method policy  : {method_policy}")
    from .gwas_analysis import run_if_compatible as _run_gwas_audit
    use_validated_adapters = method_policy in {"validated", "hybrid"}
    gwas_metrics = (_run_gwas_audit(
        man, out_dir=analysis_out, analysis_spec=req.analysis_spec,
        claim_text=f"{hyp.get('statement', '')} {req.testable_claim or ''}", log=trace)
        if use_validated_adapters else None)
    skill_metrics = (None if gwas_metrics is not None or not use_validated_adapters else
                     _run_local_de_adapter(req, man, out_dir=analysis_out, trace=trace, kb=kb))
    # Requirements may plan a weaker test the deposited data can decide. The generator's
    # contract describes the ideal data, so it must not veto that plan; the result is labelled.
    indirect = str(req.rationale or "").lstrip().upper().startswith("INDIRECT TEST")
    if indirect:
        result["indirect_test"] = True
    if gwas_metrics is not None:
        result["execution_trace"]["analysis_attempted"] = True
        metrics = _normalize_executor_metrics(gwas_metrics, man)
        result["produced_by"] = gwas_metrics["produced_by"]
        result["execution_bundle"] = {
            "manifest": {"method": "GWAS Catalog association audit",
                         "method_note": gwas_metrics["evidence_scope"]},
            "outputs": {"GWAS association audit": gwas_metrics["audit_table"]},
        }
        trace("    produced_by : validated GWAS Catalog audit (no generated statistics)")
        execute = False
    elif not indirect and (contract_check := _dataset_contract_mismatch(hyp, man))[0]:
        # A generic coder can produce plausible numbers from the wrong table.  A typed
        # contract mismatch is therefore a scientific stop, not a prompt-engineering hint.
        reason, suitability = contract_check
        trace(f"    -> NOT ASSESSABLE: {reason}")
        result.update({"status": "not_assessable", "error": reason,
                       "produced_by": "dataset_contract_guard",
                       "dataset_contract_check": suitability})
        if run is not None:
            run.set_status(idx, "not_assessable")
        return result
    elif skill_metrics is not None:
        result["execution_trace"]["analysis_attempted"] = True
        if not skill_metrics.get("ok"):
            trace(f"    -> {skill_metrics.get('produced_by', 'LOCAL SKILL').upper()} ANALYSIS FAILED: "
                  f"{skill_metrics.get('reason', 'unknown')}")
            result.update({"status": "execution_failed", "error": skill_metrics.get("reason"),
                           "produced_by": skill_metrics.get("produced_by", "local_skill"), "metrics": skill_metrics})
            if run is not None:
                run.set_status(idx, "execution_failed")
            return result
        metrics = _normalize_executor_metrics(skill_metrics, man)
        from .de_results import reduce_de
        reduced = reduce_de(skill_metrics)
        result["analysis_result"] = reduced.to_dict()
        # Predicted-vs-observed: the hypothesis's own genes and directions checked against the
        # actual DE table (deterministic, auditable). Attached to the metrics so the judge sees
        # an explicit expectation table, and used as the deterministic verdict for DE — the
        # rule that previously abstained on every DE run.
        try:
            from .hypothesis_verdict import check_from_bundle
            direction_check = check_from_bundle(hyp, req, skill_metrics)
            result["direction_check"] = direction_check
            metrics["direction_check"] = direction_check
            trace(f"    [DIRECTION CHECK] verdict={direction_check['verdict']} "
                  f"(decisive={direction_check['decisive']}): "
                  f"{direction_check['n_match']} matched, {direction_check['n_contradict']} "
                  f"contradicted, {direction_check['n_significant']} significant of "
                  f"{direction_check['n_measured']} measured "
                  f"({direction_check['n_expected']} expected; source={direction_check['source']})")
            for pg in direction_check.get("per_gene", [])[:8]:
                trace(f"      {pg['gene']:10.10s}  expected={pg.get('expected') or 'n/a':4s} "
                      f"outcome={pg.get('outcome', '?'):16s} "
                      f"log2fc={pg.get('log2fc') if pg.get('log2fc') is not None else 'n/a'} "
                      f"padj={pg.get('padj') if pg.get('padj') is not None else 'n/a'}")
        except Exception as exc:
            # The DE result stands on its own; the check is an interpretation layer. But its
            # absence must be visible, not silent — a skipped check and an untested check
            # would otherwise be indistinguishable downstream.
            result["direction_check"] = {"verdict": "error",
                                         "error": f"{type(exc).__name__}: {exc}"}
            trace(f"    [DIRECTION CHECK] failed: {type(exc).__name__}: {exc}")
        from .summarizer import analyze_result
        # Claim-bearing keys FIRST: the narrative payload is truncated downstream, and the
        # hypothesis statement + predicted-vs-observed check must never be what gets cut.
        result["analysis_narrative"] = analyze_result(
            {"hypothesis_statement": str(hyp.get("statement", ""))[:400],
             "direction_check": result.get("direction_check"),
             **reduced.to_dict(),
             "biological_context": evidence_context}, llm_fn)
        # Preserve native local-DE artifacts for the scientist-facing report.  The generic
        # artifact renderer is still used below for a compact summary, but it cannot replace
        # PCA/MA plots or the full DE result table produced by the validated executor.
        result["execution_bundle"] = skill_metrics
        trace(f"    {skill_metrics.get('produced_by', 'local skill')} metrics: {metrics.get('n', 0)} genes, "
              f"groups={skill_metrics.get('group_counts', {})}")
        result["produced_by"] = skill_metrics.get("produced_by", "local_skill")
        # For public-data runs, retrieve real Europe PMC records about completed top signals.
        # This happens after statistics and is recorded as context only: it cannot alter a
        # p-value, FDR, method choice, or verdict.
        if llm_fn is not None and not offline and os.environ.get("BIOEXEC_RESULT_LITERATURE", "1") != "0":
            try:
                from .result_literature import contextualise, write
                result_literature = contextualise(skill_metrics, question=req.testable_claim or req.statement,
                                                   llm_fn=llm_fn)
                result["result_literature"] = result_literature
                if run is not None:
                    write(result_literature, run.analysis_dir(idx))
                trace(f"    [EUROPE PMC] result-context search: {len(result_literature.get('records', []))} record(s); "
                      "context only, excluded from computed verdict")
            except Exception as exc:
                trace(f"    [EUROPE PMC] result-context search skipped: {type(exc).__name__}: {exc}")
        # A distinct agent plans follow-ups from the completed artifact manifest and the local
        # ClawBio catalog. It cannot see raw data and cannot launch a potentially networked
        # skill; recommendations always require an explicit scientist decision.
        if llm_fn is not None and os.environ.get("BIOEXEC_FOLLOWUP_AGENT", "1") != "0":
            try:
                from .followups import recommend
                followups = recommend(skill_metrics, question=req.testable_claim or req.statement, llm_fn=llm_fn)
                result["followup_recommendations"] = followups
                if run is not None:
                    (run.analysis_dir(idx) / "followup_recommendations.json").write_text(
                        json.dumps(followups, indent=2))
                trace(f"    [FOLLOW-UP AGENT] {len(followups.get('recommendations', []))} recommendation(s); "
                      "none executed automatically")
            except Exception as exc:
                trace(f"    [FOLLOW-UP AGENT] skipped: {type(exc).__name__}: {exc}")
        execute = False  # skip the generic codegen branch below
    elif method_policy == "validated":
        reason = ("No validated analysis adapter matches the hypothesis analysis contract "
                  f"({spec_kind or 'unspecified'}). This is non-assessable by the selected "
                  "method, not evidence against the hypothesis.")
        trace(f"    -> NOT ASSESSABLE: {reason}")
        result.update({"status": "not_assessable", "error": reason,
                       "produced_by": "validated_adapter_router"})
        if run is not None:
            run.set_status(idx, "not_assessable")
        return result
    elif execute:
        result["execution_trace"]["analysis_attempted"] = True
        trace("  -- STAGE 3  EXECUTOR (Planner -> Coder -> sandbox -> verifier) " + "-" * 13)
        inputs = prov.executor_inputs(man) if hasattr(prov, "executor_inputs") else None
        exec_log = run.path("exec", idx, "log") if run is not None else None
        # Provider's answer-stripped data-handling brief for the Planner (method + data shape
        # only). One-way guidance; the Executor still owns the plan. Findings are stripped and
        # any removed sentence is surfaced, so a leak attempt is visible in the trace.
        brief, stripped, brief_err = build_executor_brief(req, hyp, man, llm_fn)
        if brief:
            trace(f"    data-handling brief prepared ({len(brief)} chars) -> Planner")
        if stripped:
            trace(f"    [LEAKAGE-GUARD] stripped {len(stripped)} finding-bearing "
                  f"sentence(s) from the brief")
        if brief_err:
            trace(f"    (brief skipped: {brief_err})")
        result["data_brief"] = brief
        # (b) Adaptive step timeout for a big staged matrix. Streaming a multi-GB gz line-by-line
        # takes minutes; the 180s default was too short, so the executor gave up on the transcript
        # filter and fell back to a gene-level primitive (the pancan_xena run). Give big-file steps
        # room — 15 min — so the codegen can actually complete the stream-filter.
        big = max((int(i.bytes or 0) for i in man.items
                   if i.kind == "dataset" and i.status in ("staged", "cached")), default=0)
        step_timeout = max(exec_timeout, 900.0) if big >= 300 * 1024 ** 2 else exec_timeout
        if step_timeout != exec_timeout:
            trace(f"    big matrix staged ({big/1024**3:.1f} GB) -> executor step timeout "
                  f"{exec_timeout:.0f}s → {step_timeout:.0f}s (room to stream-filter)")
        with instrument.timed("executor", hyp=idx):
            raw, log_ref, exec_err = run_executor_stage(req, man, trace, exec_model,
                                                        step_timeout, max_code_retries,
                                                        inputs=inputs, log_path=exec_log,
                                                        brief=brief)
        if run is not None and log_ref:
            run.record(idx, "exec", log_ref)
        result["executor_log"] = log_ref
        if exec_err or not raw:
            trace("")
            trace(f"    -> EXECUTOR PRODUCED NO USABLE METRICS: {exec_err or 'empty payload'}")
            trace("       Recorded as-is. The retry loop already had its attempts.")
            result["status"] = "execution_failed"
            result["error"] = exec_err
            return result
        metrics = _normalize_executor_metrics(raw, man)
        trace("")
        gtex = (metrics.get("sources") or {}).get("gtex")
        if gtex is not None:
            trace(f"    metrics recovered from generated code: {gtex.get('n_found')} genes "
                  f"profiled, mean tau {gtex.get('mean_tau')}")
        else:
            keys = [k for k in metrics if k not in
                    ("genes_requested", "genes_resolved", "genes_rejected",
                     "unmet_resources", "produced_by")]
            trace(f"    metrics recovered from generated code: {', '.join(keys[:8]) or '(none)'}")
        trace(f"    produced_by : {metrics['produced_by']}")
        result["produced_by"] = metrics["produced_by"]
    elif skill_metrics is None:
        result["execution_trace"]["analysis_attempted"] = True
        trace("  -- STAGE 3  ANALYSIS (frozen vetted tools, not generated code) " + "-" * 13)
        metrics = AN.run_analysis(req, man)
    if metrics.get("error"):
        trace(f"    {metrics['error']}")
        result["status"] = "analysis_failed"
        return result
    result["execution_trace"]["metrics_emitted"] = True
    for name, src in (metrics.get("sources") or {}).items():
        if not isinstance(src, dict) or "per_gene" not in src:
            trace(f"    {name}: {src}")
            continue
        trace(f"    source {name}: {src['n_found']}/{src['n_requested']} genes found, "
              f"mean tau {src.get('mean_tau')}, "
              f"{src.get('n_tissue_restricted')} restricted, "
              f"{src.get('n_ubiquitous')} ubiquitous, "
              f"{src.get('n_testis_restricted')} testis-restricted")
        for g, p in sorted(src["per_gene"].items()):
            if not p.get("found"):
                trace(f"      {g:10.10s}  not found in this source")
                continue
            # Generated code may omit fields the frozen tools always supply, so every value
            # is formatted defensively — a missing field prints as absent, never crashes the
            # run and never gets silently substituted with a plausible number.
            tau = p.get("tau")
            tpm = p.get("max_tpm")
            tau_s = f"{tau:<6.3f}" if isinstance(tau, (int, float)) else f"{'n/a':<6s}"
            tpm_s = f"{tpm:>10.2f}" if isinstance(tpm, (int, float)) else f"{'n/a':>10s}"
            cls_s = str(p.get("classification") or "n/a")
            top_s = str(p.get("max_tissue") or "n/a")[:26]
            trace(f"      {g:10.10s}  tau={tau_s} {cls_s:<18s} top={top_s:<26s} {tpm_s}"
                  + ("  [testis-restricted]" if p.get("testis_restricted") else ""))
    conc = metrics.get("concordance")
    if conc:
        trace(f"    cross-source agreement: {conc['n_agree']}/{conc['n_comparable']} "
              f"(rate {conc['agreement_rate']})")

    # -- stage 4: verdict ------------------------------------------------------
    trace("")
    trace("  -- STAGE 4  VERDICT (judge reads structured metrics, never prose) " + "-" * 9)
    verdict = AN.judge(req, metrics, llm_fn=llm_fn)
    trace(f"    status    : {verdict['status'].upper()}   (judge: {verdict.get('judge')})")
    trace(f"    rationale : {verdict.get('rationale', '')[:400]}")
    if verdict.get("limits"):
        trace(f"    limits    : {verdict['limits'][:300]}")
    if "agrees_with_rule" in verdict:
        if verdict["agrees_with_rule"] is None:
            trace("    rule check: no deterministic rule exists for this analysis shape "
                  "(the rule abstained; abstention is not disagreement)")
        else:
            trace(f"    rule check: deterministic said {verdict['deterministic_status']} -> "
                  f"{'AGREES' if verdict['agrees_with_rule'] else 'DISAGREES'}")
    if verdict.get("resolution_mismatch"):
        trace("    *** RESOLUTION MISMATCH: isoform-level claim vs gene-level data — the "
              "verdict binds")
        trace("        only the gene-level reading (see limits).")
    if verdict.get("note"):
        trace(f"    note      : {verdict['note']}")
    if metrics.get("unmet_resources"):
        trace(f"    unmet     : {', '.join(metrics['unmet_resources'])} "
              "(named by the hypothesis, no resolver)")

    result.update({"status": verdict["status"], "judge": verdict.get("judge"),
                   "rationale": verdict.get("rationale", ""),
                   "agrees_with_rule": verdict.get("agrees_with_rule"),
                   "resolution_mismatch": bool(verdict.get("resolution_mismatch")),
                   "metrics": metrics})
    result["execution_trace"]["verdict_completed"] = True

    # -- stage 4b: literature corroboration (a SEPARATE axis, never merged into the data verdict)
    # An INDEPENDENT published finding is real external evidence — especially valuable when the
    # data verdict is UNCERTAIN (our data ceiling). The source paper A and same-group reports are
    # excluded; every cited paper is a real fetched record (no hallucinated PMIDs). Corroboration
    # is a NETWORK activity (literature search), so it is skipped offline — an offline run cannot
    # reach the literature index, and must not pretend to.
    if llm_fn is None:
        result["corroboration"] = {
            "status": "unavailable", "supporting": [], "refuting": [],
            "records_assessed": [], "considered": 0, "excluded_same_source": 0,
            "independence_note": "literature corroboration not run: no model backend",
            "query": "",
        }
    elif offline:
        result["corroboration"] = {
            "status": "unavailable", "supporting": [], "refuting": [],
            "records_assessed": [], "considered": 0, "excluded_same_source": 0,
            "independence_note": "literature corroboration not run: offline mode",
            "query": "",
        }
    else:
        trace("")
        trace("  -- STAGE 4b LITERATURE CORROBORATION (independent papers, cited) " + "-" * 8)
        try:
            from . import literature as LIT
            corr = LIT.corroborate(str(hyp.get("statement", "")), llm_fn=llm_fn,
                                   source_paper=source_paper)
            result["corroboration"] = corr.to_dict()
            trace(f"    status    : {corr.status.upper()}  "
                  f"(supporting {len(corr.supporting)}, refuting {len(corr.refuting)})")
            trace(f"    {corr.independence_note}")
            for e in (corr.supporting + corr.refuting)[:4]:
                trace(f"      - {e['citation']}: {e['evidence'][:100]}")
        except Exception as e:
            result["corroboration"] = {
                "status": "unavailable", "supporting": [], "refuting": [],
                "records_assessed": [], "considered": 0, "excluded_same_source": 0,
                "independence_note": ("literature corroboration failed: "
                                      f"{type(e).__name__}: {e}"),
                "query": "",
            }
            trace(f"    (corroboration skipped: {type(e).__name__})")

    # HYP-24: render the analysis a scientist reads (table + figure) into analysis/hN/, from
    # the structured metrics — deterministic, no raw data to a model. The report embeds it.
    if run is not None:
        from . import analysis_artifacts as AAR
        art = AAR.render(_report_metrics(metrics), run.analysis_dir(idx),
                         title=str(hyp.get("statement", ""))[:70], status=verdict["status"])
        result["analysis"] = art.to_dict()
        for p in (art.table, art.figure):
            if p:
                run.record(idx, "analysis", p)
        run.set_status(idx, verdict["status"])
    return result


def _report_metrics(metrics: dict) -> dict:
    """Flatten the pipeline's nested `sources.<db>.per_gene` metrics into a shape the general
    artifact renderer can chart, without teaching the renderer about this pipeline's schema.

    Picks the first source's per-gene table (the analysis a reader wants) plus the scalar
    summary, so `analysis_artifacts` stays domain-agnostic while still getting a real table.
    """
    if not isinstance(metrics, dict):
        return {}
    flat: dict[str, Any] = {k: v for k, v in metrics.items()
                            if isinstance(v, (int, float, str, bool))}
    for name, src in (metrics.get("sources") or {}).items():
        if isinstance(src, dict) and isinstance(src.get("per_gene"), dict):
            flat["per_item"] = {g: {kk: vv for kk, vv in p.items()
                                    if isinstance(vv, (int, float, str, bool))}
                                for g, p in src["per_gene"].items() if p.get("found")}
            for sk in ("n_found", "mean_tau", "n_tissue_restricted", "n_testis_restricted"):
                if sk in src:
                    flat[f"{name}_{sk}"] = src[sk]
            break
    conc = metrics.get("concordance")
    if isinstance(conc, dict) and "agreement_rate" in conc:
        flat["agreement_rate"] = conc["agreement_rate"]
    return flat


# ── run driver ──────────────────────────────────────────────────────────────────
def run_batch(hyps: list[dict], label: str, prov: Provisioner, trace: Trace,
              llm_fn=None, top_k: Optional[int] = None, run=None, **exec_kw) -> list[dict]:
    """Rank, optionally trim to top-k, then run the chain on each.

    Ranking uses the generator's `overall_score` — the ranker is never duplicated. `top_k` trims after ranking,
    so a bounded run tests the hypotheses the generator itself rated highest rather than an
    arbitrary slice.
    """
    ranked = sorted(hyps, key=lambda h: float(h.get("overall_score") or 0), reverse=True)
    if top_k:
        ranked = ranked[:top_k]
    trace("")
    trace(_RULE)
    trace(f"SOURCE: {label}   ({len(ranked)} hypotheses)")
    trace(_RULE)
    # The sibling set is every OTHER hypothesis in this batch, so Requirements can see overlap
    # and avoid re-requesting the same data (§5). process_one drops the hypothesis's own
    # statement from the list it is given.
    siblings = [str(h.get("statement", "")) for h in ranked]

    # PER-HYPOTHESIS CHECKPOINTING. Each completed result is persisted to results/h{rank}.json the
    # moment it finishes; on a re-run against the same run dir (a --stamp-pinned resume after an
    # OOM), an already-done hypothesis is loaded from disk and NOT recomputed. This means an OOM
    # deep in a top-k run resumes from the next unfinished hypothesis instead of restarting the
    # whole paper — and the final report still aggregates ALL k results (loaded + fresh).
    ckpt_dir = (run.root / "results") if run is not None else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for i, h in enumerate(ranked, 1):
        ck = (ckpt_dir / f"h{i}.json") if ckpt_dir is not None else None
        if ck is not None and ck.exists():
            try:
                results.append(json.loads(ck.read_text()))
                trace(f"  [RESUME] hypothesis {i}/{len(ranked)} already complete — loaded from "
                      f"{ck.name} (not recomputed)")
                if run is not None:
                    run.set_status(i, results[-1].get("status", "not_tested"))
                continue
            except Exception:
                pass                       # unreadable checkpoint -> recompute
        r = process_one(h, prov, trace, i, len(ranked), llm_fn, run=run,
                        sibling_statements=siblings, **exec_kw)
        results.append(r)
        if ck is not None:
            try:
                ck.write_text(json.dumps(r, indent=2, default=str))   # checkpoint immediately
            except Exception:
                pass
    return results


def scoreboard(results: list[dict], trace: Trace, label: str = "") -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    trace("")
    trace(_SUB)
    trace(f"SCOREBOARD{(' — ' + label) if label else ''}")
    trace(_SUB)
    total = len(results)
    for status in ("supported", "refuted", "uncertain", "not_testable",
                   "provision_failed", "analysis_failed", "not_tested"):
        if counts.get(status):
            pct = 100.0 * counts[status] / total if total else 0
            trace(f"  {status:18s} {counts[status]:3d}  ({pct:4.1f}%)")
    tested = sum(counts.get(s, 0) for s in ("supported", "refuted", "uncertain"))
    trace(f"  {'-' * 34}")
    trace(f"  {'total':18s} {total:3d}")
    trace(f"  computationally tested: {tested}/{total}"
          + (f"  ({100.0 * tested / total:.1f}% of hypotheses reached a verdict)"
             if total else ""))
    # If any verdict came from the rehearsal stub, say so here — the scoreboard is the part
    # people screenshot, and a stub verdict must not travel without its provenance.
    stubbed = {r.get("produced_by") for r in results if r.get("produced_by")}
    for p in sorted(x for x in stubbed if "stub" in x):
        trace(f"  ** {sum(1 for r in results if r.get('produced_by') == p)} verdict(s) "
              f"produced_by: {p}")
    mismatch = sum(1 for r in results if r.get("resolution_mismatch"))
    if mismatch:
        trace(f"  of which isoform-level claims judged on gene-level data: {mismatch}")
        trace("    (those verdicts bind only the gene-level reading — see per-hypothesis limits)")
    return counts


def _install_http_cache() -> None:
    """Wire the transport HTTP cache at startup. No-op unless BIOEXEC_CACHE is set."""
    if not os.environ.get("BIOEXEC_CACHE"):
        return
    try:
        from .. import http_cache
        http_cache.install()
    except Exception:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="paper -> hypotheses -> requirements -> "
                                             "provisioning -> evidence")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hypotheses", help="an existing hypotheses.json")
    src.add_argument("--sweep-dir", help="directory of <model>/hypotheses.json (model sweep)")
    src.add_argument("--paper", help="PDF to run the hypothesis generator on first")
    ap.add_argument("--model-profile", default="dry_run", help="generator profile (--paper)")
    ap.add_argument("--generator-config", default=None, help="generator config json (--paper)")
    ap.add_argument("--prompt", default="", help="scientist's scope/method instructions")
    ap.add_argument("--backend", default=None,
                    help="LLM backend for OUR agents: openrouter | ollama | argo | stub")
    ap.add_argument("--model", default=None, help="model id for our agents")
    ap.add_argument("--stage-dir", default="outputs/demo/stage")
    ap.add_argument("--out-dir", default="outputs/demo")
    ap.add_argument("--top-k", type=int, default=5,
                    help="how many top-ranked hypotheses to carry through (default 5)")
    ap.add_argument("--generator-allow-host", action="append", default=None,
                    help="host the generator may reach despite the data-access guard "
                         "(repeatable). Needed for a hosted model profile; dry_run and local "
                         "Ollama need none.")
    ap.add_argument("--execute", action="store_true",
                    help="run stage 3 through the REAL agentic executor (Planner->Coder->"
                         "sandbox->verifier) instead of calling the frozen tools directly")
    ap.add_argument("--exec-timeout", type=float, default=180.0,
                    help="per-step sandbox timeout for --execute (default 180s; the 45s "
                         "default was too tight once real files are involved)")
    ap.add_argument("--max-code-retries", type=int, default=3,
                    help="coder retries on failure, each seeing its own prior code + stderr")
    ap.add_argument("--max-browse-steps", type=int, default=12,
                    help="how many search/navigate steps the PROVIDER may take per resource "
                         "it has to find on the open web (0 disables browsing)")
    ap.add_argument("--max-browse-bytes", type=int, default=500_000_000,
                    help="size cap for a browse-DISCOVERED download (default 500MB). Unlike the "
                         "curated accessors (each has its own explicit ceiling, e.g. 10GB for "
                         "Xena), a browse-found file's size is unknown in advance — found live "
                         "2026-07-29: an 'Optional:' item (not required for the hypothesis) pulled "
                         "an unbounded multi-GB DepMap file and ran out the clock before Stage 3 "
                         "was ever reached. This caps the blast radius of any single browse hit.")
    ap.add_argument("--offline", action="store_true", help="no downloads; mirror must be warm")
    ap.add_argument("--no-install", action="store_true", help="never pip install")
    ap.add_argument("--quiet", action="store_true", help="write the trace but do not echo")
    ap.add_argument("--stamp", default=None,
                    help="run stamp (YYMMDD_HHMM). Defaults to now. `run.py` passes its own "
                         "so the entrypoint and this orchestrator write to ONE run folder "
                         "instead of two that differ whenever a run crosses a minute boundary.")
    args = ap.parse_args(argv)
    _method_policy()  # fail fast on a bad BIOEXEC_METHOD_POLICY before any stage runs

    # Install the transport HTTP cache at the entrypoint (previously built but never wired).
    # A pure passthrough no-op unless BIOEXEC_CACHE is set; with BIOEXEC_HTTP_MODE=pinned it
    # serves staged data from cache and raises OfflineCacheMiss on an unstaged dependency —
    # which is what makes an offline compute node (HYP-36) reproducible.
    _install_http_cache()

    stamp = args.stamp or datetime.now().strftime("%y%m%d_%H%M")
    out_dir = Path(args.out_dir)
    run = RunDir(out_dir, stamp)
    trace = Trace(run.master_log, echo=not args.quiet)

    # our agents' LLM (independent of the generator's model)
    llm_fn = None
    model = None
    backend_desc = "deterministic (no LLM)"
    if args.backend:
        # The executor loop reads its backend from the environment, so this must be set even
        # for `stub` — that is what makes a free end-to-end rehearsal of --execute possible.
        os.environ["EXECUTOR_LLM_BACKEND"] = args.backend
        from ..loop import llm as _llm
        if args.model:
            # `--model` may be a REGISTRY KEY (nemotron-super-120b-dgx) or a raw provider id
            # (nemotron-3-super:120b). $EXECUTOR_LLM is consumed by `default_model()`, which is
            # deliberately exempt from the unknown-key check — so exporting a registry key here
            # sent that key to Ollama verbatim and every executor call 404'd
            # ("model 'nemotron-super-120b-dgx' not found") while Requirements/Provider, which
            # resolve through the registry, worked fine. Resolve to the provider id first.
            try:
                os.environ["EXECUTOR_LLM"] = _llm.resolve_spec(model=args.model).model
            except Exception:
                os.environ["EXECUTOR_LLM"] = args.model
        if args.backend == "stub":
            # Never report a model id the stub did not use. `default_model()` returns a real
            # OpenRouter id regardless of backend, and printing it here would put a model's
            # name on numbers no model produced.
            model = None
            backend_desc = f"stub — {_llm.STUB_PROVENANCE}"
            # The stub IS the (degenerate, deterministic) LLM for a rehearsal — Requirements is
            # LLM-mandatory, so stub mode still supplies a callable rather than None.
            llm_fn = lambda p: _llm.complete(p, temperature=0.0)  # noqa: E731
        else:
            # CLI accepts a registry key (for example ``nemotron-nano-30b-dgx``), while
            # Ollama must receive the concrete served tag (``nemotron-3-nano:30b``).
            # Keep the resolved provider id for every downstream executor/provider call;
            # passing the registry key here causes a misleading Ollama 404.
            requested_model = args.model or _llm.default_model()
            try:
                model = _llm.resolve_spec(model=requested_model).model
            except Exception:
                model = requested_model
            os.environ["EXECUTOR_LLM"] = model
            backend_desc = f"{args.backend} / {requested_model} ({model})"
            llm_fn = lambda p: _llm.complete(p, model=model, temperature=0.1)  # noqa: E731
            _llm.check_reachable(model=model)   # abort loudly if the model is unreachable

    from .bioknowledge import load_kb
    kb = load_kb()                      # OptimusKG subset from $BIOEXEC_KG; NullKnowledgeBase if unset
    # exec_model only when the user explicitly chose one: with it unset, the executor's
    # agents resolve per-role (BIOEXEC_<ROLE>_MODEL / models.yaml roles), falling back to
    # the $EXECUTOR_LLM exported above — identical to the old single-model behaviour.
    exec_kw = dict(execute=args.execute, exec_model=(model if args.model else None),
                   exec_timeout=args.exec_timeout,
                   max_code_retries=args.max_code_retries, kb=kb, offline=args.offline)

    trace.rule(f"PAPER -> HYPOTHESIS -> REQUIREMENTS -> PROVISION -> EVIDENCE\nrun_{stamp}")
    trace("")
    trace("RUN CONFIGURATION")
    trace(f"  started        : {datetime.now():%Y-%m-%d %H:%M:%S}")
    trace(f"  our agents     : {backend_desc}")
    trace(f"  knowledge graph: {'connected (OptimusKG)' if kb.available() else 'none'}"
          f"  [{os.environ.get('BIOEXEC_KG', 'BIOEXEC_KG unset')}]")
    trace(f"  stage dir      : {args.stage_dir}")
    trace(f"  http cache     : {os.environ.get('BIOEXEC_CACHE', '(disabled)')}")
    trace(f"  offline        : {args.offline}")
    trace(f"  stage 3        : {'REAL agentic executor (codegen)' if args.execute else 'frozen vetted tools'}")
    if args.execute:
        trace(f"  exec limits    : timeout={args.exec_timeout}s  "
              f"max_code_retries={args.max_code_retries}")
    trace("")
    trace("  Chain: the hypothesis generator (no internet) -> RequirementsAgent (data access BLOCKED at")
    trace("  the socket) -> Provisioner (the only networked agent) -> frozen expression tools")
    trace("  -> judge over structured metrics. Every stage is recorded below.")

    # PREFLIGHT: every integration is a soft dependency that no-ops silently when absent, which
    # once let a whole run execute with OptimusKG / Biomni lake / Biomni DB tools / Galaxy all OFF
    # and nothing said so. Print the real state loudly so a disabled integration cannot be missed.
    trace("")
    from . import preflight as _pf
    _pf.emit(trace)

    # The PROVIDER gets the model too: browsing is a reasoning task, and it is the only agent
    # allowed on the network, so discovery belongs on its side of the sovereignty line.
    prov = Provider(args.stage_dir, offline=args.offline, llm_fn=llm_fn,
                    max_browse_steps=args.max_browse_steps,
                    max_download_bytes=args.max_browse_bytes,
                       install_libs=not args.no_install, log=trace,
                       acq_model=model)   # v3 acquisition loop uses the executor's codegen model
    if args.paper:
        from .paper_data import accession_leads
        from .stance import read_paper_text
        try:
            prov.paper_leads = accession_leads(read_paper_text(args.paper))
        except Exception as e:
            trace(f"  paper data leads: could not read paper ({type(e).__name__})")
        trace(f"  paper data leads: {len(prov.paper_leads)}"
              + "".join(f"\n    - {l[:150]}" for l in prov.paper_leads))
        if prov.paper_leads and not args.offline:
            from .paper_data import describe_paper_data
            global _PAPER_DATASETS
            try:
                _PAPER_DATASETS = describe_paper_data(read_paper_text(args.paper))
            except Exception as e:
                trace(f"  paper datasets: could not describe ({type(e).__name__})")
            trace("  paper datasets (shown to Requirements):\n" + (_PAPER_DATASETS or "    none"))

    all_results: list[dict] = []
    per_model: dict[str, list[dict]] = {}

    if args.sweep_dir:
        sweep = Path(args.sweep_dir)
        model_dirs = sorted(d for d in sweep.iterdir()
                            if d.is_dir() and (d / "hypotheses.json").exists())
        trace("")
        trace(f"MODEL SWEEP: {len(model_dirs)} models under {sweep}")
        for d in model_dirs:
            hyps = load_hypotheses(str(d / "hypotheses.json"))
            res = run_batch(hyps, f"model={d.name}", prov, trace, llm_fn, args.top_k,
                            **exec_kw)
            per_model[d.name] = res
            all_results.extend(res)
            scoreboard(res, trace, label=d.name)
    else:
        if args.paper:
            from . import generator as GEN
            # Keep generator output inside this timestamped run. A shared
            # ``<mode>/generator`` directory caused parallel benchmark cells to race and a
            # later model to resume hypotheses produced by a different model.
            gen_dir = run.root / "generator"
            trace("")
            trace(_SUB)
            trace("AGENT 1  HYPOTHESIS GENERATOR (local OnKoLoop generator; data access blocked)")
            trace(_SUB)
            trace(f"  paper          : {args.paper}")
            trace(f"  model profile  : {args.model_profile}")
            allow = set(args.generator_allow_host or [])
            if allow:
                trace(f"  guard allowlist: + {', '.join(sorted(allow))}")
            # RESUME: generation is non-deterministic, so on a re-run (a --stamp-pinned resume
            # after an OOM) we MUST reuse the SAME hypotheses — regenerating would produce a
            # different set and orphan the per-hypothesis checkpoints. If the generator output
            # already exists, load it and skip generation.
            existing_hyp = gen_dir / "hypotheses.json"
            if existing_hyp.exists():
                trace(f"  [RESUME] reusing existing generator output {existing_hyp} "
                      f"(not regenerating — keeps hypotheses stable across a resume)")
                hyp_json, guard_summary = str(existing_hyp), "reused (resume)"
            else:
                try:
                    with instrument.timed("generator"):
                        hyp_json, guard_summary = GEN.generate(
                            [args.paper], gen_dir, model_profile=args.model_profile,
                            config=args.generator_config, extra_allow=allow, log=trace)
                except Exception as e:
                    trace(f"  generator FAILED: {type(e).__name__}: {e}")
                    trace("  (not retried unguarded — that would change what the run claims)")
                    trace.flush()
                    return 1
            trace(f"  network guard  : {guard_summary}")
            trace(f"  hypotheses     : {hyp_json}")
            generator_desc = f"OnKoLoopRunner profile={args.model_profile}"
            hyps = load_hypotheses(hyp_json)
            label = f"paper={Path(args.paper).name}"
        else:
            hyps = load_hypotheses(args.hypotheses)
            guard_summary = "n/a (hypotheses loaded from file, generator not run)"
            generator_desc = f"pre-generated: {Path(args.hypotheses).name}"
            label = f"file={Path(args.hypotheses).name}"
        if not hyps:
            trace("\nNo hypotheses to process.")
            trace.flush()
            return 1

        # Agent 1b: STANCE (HYP-16). Where each hypothesis stands relative to the paper's
        # CENTRAL CLAIM — a reasoning judgment about the paper, kept strictly apart from the
        # validation judgment the executor makes later against data. Extracted once, applied
        # per hypothesis, written onto the hypothesis dict so it flows through every existing
        # path. Skipped honestly with no paper: data+prompt mode has nothing to be for or
        # against, and the label is UNKNOWN rather than a guessed NEUTRAL.
        from . import stance as STANCE
        with instrument.timed("stance"):
            central_claim = STANCE.extract_central_claim(args.paper, llm_fn=llm_fn)
            STANCE.annotate(hyps, central_claim, llm_fn=llm_fn)
        trace("")
        if central_claim.known:
            trace(f"  central claim  : {central_claim.statement[:180]}")
            trace(f"    decided_by   : {central_claim.decided_by}")
            dist: dict[str, int] = {}
            for h in hyps:
                lab = h.get("stance", {}).get("label", "UNKNOWN")
                dist[lab] = dist.get(lab, 0) + 1
            trace("  stance dist    : " + ", ".join(f"{k}={v}" for k, v in sorted(dist.items())))
        else:
            trace(f"  central claim  : (none — {central_claim.note})")

        # Agent 1 output: SELECT (HYP-20) — hard-gate the not-computationally-testable, then
        # rank survivors by the executor-oriented re-weighting (falsifiability + specificity +
        # feasibility up, risk down; never on stance), take top-k, write one artifact each.
        from . import generator as GEN
        extracted, dropped = GEN.ground_and_select(
            hyps, top_k=args.top_k or 5, weights=GEN.SELECTION_WEIGHTS, gate=True,
            diversify_claims=True, log=trace)
        trace("")
        trace(f"  selected {len(extracted)} of {len(hyps)} hypotheses "
              f"(hard gate dropped {len(dropped)} as not computationally testable; "
              f"survivors ranked by selection weighting, top {args.top_k or 5})")
        covered_claims = sorted({str(cid) for ex in extracted
                                 for cid in ex.raw.get("source_claim_ids", [])})
        trace(f"  claim portfolio: {len(covered_claims)} distinct source claim(s) covered"
              + (f" — {', '.join(covered_claims)}" if covered_claims else " — NONE"))
        for h in dropped:
            trace(f"    dropped (not testable): {str(h.get('statement',''))[:120]}")
        for ex in extracted:
            run.register(ex.rank, ex.hypothesis_id, ex.statement, ex.overall_score)
            p = GEN.write_artifact(run, ex, guard_summary=guard_summary,
                                   generator_desc=generator_desc)
            ns = ex.next_step
            trace(f"    h{ex.rank}  score={ex.overall_score}  "
                  f"predictions={len(ns.predictions)} plan={len(ns.experiment_plan)} "
                  f"future={len(ns.future_directions)}  -> {p.relative_to(out_dir)}")
            if ns.empty:
                trace(f"         (no next-step content — nothing for the requirements "
                      f"agent to key on)")

        # Identity of the source paper (Paper A), so the corroboration axis can EXCLUDE it (and
        # same-group reports) — corroboration must be INDEPENDENT of the paper the hypothesis
        # was derived from. Content-based (stem + central-claim thesis), since we rarely have A's DOI.
        from . import literature as LIT
        source_paper = LIT.SourcePaper(stem=Path(args.paper).stem if args.paper else "",
                                       claim_text=central_claim.statement or "")
        all_results = run_batch([ex.raw for ex in extracted], label, prov, trace, llm_fn,
                                None, run=run, central_claim=central_claim.statement,
                                source_paper=source_paper, user_prompt=args.prompt, **exec_kw)
        scoreboard(all_results, trace)

    # cross-model comparison
    if per_model:
        trace("")
        trace(_RULE)
        trace("CROSS-MODEL COMPARISON")
        trace("The verification half is identical for every model, so these differences are")
        trace("differences in the GENERATORS: how testable a claim each model proposes.")
        trace(_RULE)
        trace(f"  {'model':44.44s} {'n':>3s} {'testable':>9s} {'sup':>4s} {'ref':>4s} "
              f"{'unc':>4s} {'wet-lab':>8s}")
        rows = []
        for name, res in per_model.items():
            n = len(res)
            c = {s: sum(1 for r in res if r["status"] == s)
                 for s in ("supported", "refuted", "uncertain", "not_testable")}
            tested = c["supported"] + c["refuted"] + c["uncertain"]
            rows.append((tested / n if n else 0, name, n, tested, c))
        for rate, name, n, tested, c in sorted(rows, reverse=True):
            trace(f"  {name:44.44s} {n:3d} {rate * 100:8.1f}% {c['supported']:4d} "
                  f"{c['refuted']:4d} {c['uncertain']:4d} {c['not_testable']:8d}")
        scoreboard(all_results, trace, label="ALL MODELS")

    if run.entries:
        from . import artifacts as ART
        meta = {"backend": backend_desc, "stage_dir": args.stage_dir,
                "execute": args.execute, "top_k": args.top_k,
                "central_claim": central_claim.to_dict(),
                "mode": "paper", "git_sha": ART.git_sha(),
                "command": f"bioexec --mode paper --paper {args.paper}" if args.paper else ""}
        # Agent 5: one summary across ALL hypotheses. Deterministic core always; the LLM
        # narrative only when a backend exists, and only ever appended beneath the numbers.
        from .summarizer import write_summary
        summary_path, rollup = write_summary(run, all_results, meta=meta, llm_fn=llm_fn)
        # HYP-28/29: the deliverable — report.md (assembled, never computed) + a ZIP bundle.
        from . import report as REPORT
        report_path = REPORT.assemble_report(run, all_results,
                                             central_claim=central_claim.to_dict(),
                                             meta=meta, llm_fn=llm_fn)
        pdf_path = REPORT.build_pdf(run, all_results, central_claim=central_claim.to_dict(),
                                    meta=meta)
        # Combined "Biology Hypothesis Loop Report" — the generator's native format (P. Surana's
        # onko_loop) with THIS system's executor results (data validation + independent
        # literature corroboration) woven into each tested hypothesis. Written into the run dir so
        # it rides in the ZIP. Best-effort; never blocks the deliverable.
        combo = {}
        try:
            # Persist the full per-hypothesis results (incl. verdict + corroboration) so the
            # combined report is regenerable post-hoc and the run is fully self-describing.
            (run.root / "results.json").write_text(json.dumps(all_results, indent=2, default=str),
                                                   encoding="utf-8")
        except Exception:
            pass
        try:
            from . import onko_report as HLR
            gen_json = run.root / "generator" / "hypotheses.json"
            if gen_json.exists():
                # Executed verdicts land back on the hypotheses in a durable artifact
                # (hypotheses_with_verdicts.json); hypotheses.json itself stays immutable.
                try:
                    from .refinement import write_back_verdicts
                    wb = write_back_verdicts(gen_json, all_results)
                    if wb:
                        trace(f"  verdict write-back: {wb}")
                except Exception as e:
                    trace(f"  (verdict write-back skipped: {type(e).__name__})")
                combo = HLR.assemble(gen_json, all_results,
                                     run.root / "report_detailed.md",
                                     run.root / "report_detailed.pdf", meta=meta)
        except Exception as e:
            trace(f"  (combined report skipped: {type(e).__name__})")
        zip_path = REPORT.build_zip(run)
        trace(f"  report            : {report_path}")
        if pdf_path:
            trace(f"  report (pdf)      : {pdf_path}")
        if combo.get("md"):
            trace(f"  combined report   : {combo['md']}"
                  + (f"  (+ pdf)" if combo.get("pdf") else ""))
        trace(f"  deliverable ZIP   : {zip_path}")
        trace("")
        trace(_SUB)
        trace("AGENT 5  SUMMARY (across all hypotheses)")
        trace(_SUB)
        trace(f"  reached a verdict : {rollup['n_tested']}/{rollup['n_hypotheses']}")
        sv = rollup["sovereignty"]
        trace(f"  sovereignty       : {sv['n_clean']}/{sv['n_hypotheses']} reasoned with no "
              f"data-host access")
        gf = rollup["gene_funnel"]
        trace(f"  gene funnel       : {gf['proposed']} proposed -> {gf['resolved']} resolved "
              f"-> {gf['found_in_data']} found in data")
        if gf["rejected"]:
            trace(f"  rejected symbols  : {', '.join(gf['rejected'])}")
        if rollup["resolution_mismatch"]:
            trace(f"  resolution caveat : {rollup['resolution_mismatch']} verdict(s) bind "
                  f"only the gene-level reading")
        trace(f"  written to        : {summary_path}")

        chain = run.write_chain(meta=meta)
        trace("")
        trace(_SUB)
        trace("TRACEABLE ARTIFACTS")
        trace(_SUB)
        trace(f"  index: {chain}")
        for rank, paths in run.relpaths().items():
            e = run.entries[rank]
            trace(f"  h{rank} [{e.status}]  " + "  ".join(f"{k}={v}" for k, v in paths.items()))

    trace("")
    trace(_RULE)
    trace(f"finished {datetime.now():%Y-%m-%d %H:%M:%S}")
    trace(f"trace written to {trace.path}")
    trace(_RULE)
    trace.flush()

    # machine-readable sibling for downstream tooling (the .log stays the human artifact)
    (out_dir / f"run_{stamp}_results.json").write_text(
        json.dumps({"results": all_results,
                    "per_model": {k: [r["status"] for r in v] for k, v in per_model.items()}},
                   indent=2, default=str))
    print(f"\ntrace: {trace.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
