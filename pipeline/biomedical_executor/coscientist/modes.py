"""Modes 2 and 3 orchestration (HYP-25/26/27) — Paper+Data and Data+Prompt.

Mode 1 (paper) lives in `demo_pipeline`. This adds the two modes that involve the user's own
data, reusing the SAME spine — `demo_pipeline.process_one` runs Requirements → Provider →
Executor → judge → analysis per hypothesis — so the three modes converge and produce the same
`report.md` + ZIP deliverable. What differs is only where the claim comes from and, for mode 2,
one thing tested before generation.

**Mode 2 (Paper+Data).** Two additions over mode 1:
  (a) the **Step-1 anchor** — before generating anything, the paper's OWN central claim is
      tested on the user's data. Its result is reported and **gates nothing**: even if the
      paper's claim fails on this dataset, generation and testing proceed, because that failure
      is itself a finding and stopping would hide it.
  (b) **per-hypothesis routing** — Requirements is given a schema-only inventory of the user's
      data and returns `data_sufficiency`; when the provided data suffices it is used directly
      with no fetch, otherwise the Provider fetches the named gap. The route is recorded.

**Mode 3 (Data+Prompt).** The prompt is the only source of intent, classified (with the data
inventory in view) as QUESTION / HYPOTHESIS / TASK:
  * HYPOTHESIS → the prompt IS the claim; it passes the same gate + scoring as a generated one.
  * QUESTION   → seed the Generator with the prompt + data, then the normal loop.
  * TASK       → straight to the Executor as a single computational step, no hypothesis.

**User data reaches the Executor by reference.** `_DataProvider` wraps the Provider so every
manifest carries the user's files as pre-staged datasets — the Executor sees them like any
other staged input, and (sovereignty) only the schema-inventory ever reaches a model.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

from . import artifacts as ART
from . import intent as INTENT
from . import inventory as INV
from . import stance as ST
from .provider import Provider
from .resources import ProvisionedItem


# ── shared setup / teardown (mirrors demo_pipeline.main) ───────────────────────────────
def _setup_llm(backend: Optional[str], model: Optional[str]):
    """Return (llm_fn, model, backend_desc). Mirrors demo_pipeline so behaviour is identical."""
    if not backend:
        return None, None, "deterministic (no LLM)"
    os.environ["EXECUTOR_LLM_BACKEND"] = backend
    from ..loop import llm as _llm
    if backend == "stub":
        # Requirements is LLM-mandatory, so stub mode supplies the stub as the (degenerate) LLM.
        return (lambda p: _llm.complete(p, temperature=0.0)), None, f"stub — {_llm.STUB_PROVENANCE}"
    requested = model or _llm.default_model()
    spec = _llm.resolve_spec(model=requested)
    # Keep registry keys for provenance/CLI validation, but pass the backend's actual model tag
    # to legacy executor code and Biomni integrations.  Otherwise Ollama receives the key
    # ``nemotron-nano-30b-dgx`` instead of ``nemotron-3-nano:30b`` and returns 404.
    actual = spec.model
    os.environ["EXECUTOR_LLM"] = actual
    _llm.check_reachable(model=actual)
    return (lambda p: _llm.complete(p, model=actual, temperature=0.1)), actual, f"{backend} / {requested} ({actual})"


# Tokens too common to identify a file. A requirement naming the cohort ("TCGA-LUAD
# survival table") must NOT be matched by the cohort's expression matrix just because both
# say "tcga" and "luad" — that would suppress a real fetch. Only distinctive tokens count.
# "star" is deliberately NOT here. It is part of what the file IS (STAR aligner counts),
# and dropping it leaves "TCGA-LUAD.star_counts.tsv" with the single token "counts" — which
# a requirement saying only "counts" would then satisfy. Keeping it forces a two-token
# agreement and makes the match specific.
_GENERIC_TOKENS = {"tcga", "gdc", "tsv", "csv", "txt", "tab", "tabular", "gz", "zip",
                   "data", "file", "files", "matrix", "table", "dataset", "xena",
                   "hub", "download", "raw", "processed", "sample", "samples"}


def _satisfied_by_user_data(requirement_id: str, data: list[Path]) -> Optional[Path]:
    """The user file that already satisfies this requirement, or None.

    Requirement ids are LLM-written free text — "TCGA-LUAD star_counts.tsv (GDC mRNA
    quantification) - download from GDC" — while the file on disk is
    "TCGA-LUAD.star_counts.tsv". A substring test fails on the dot-versus-space alone, and
    the clinical table fails harder because the requirement omits the cohort prefix
    entirely. Both were fetched from scratch while sitting on disk, and the Provider spent
    eight browse steps failing to find files it already had.

    So: compare distinctive token SETS. A file matches when every one of its distinctive
    tokens appears in the requirement text, and it has at least one.
    """
    import re as _re

    def toks(s: str) -> set:
        return {t for t in _re.split(r"[^A-Za-z0-9]+", str(s).lower()) if len(t) > 2}

    try:
        from .db_resolver import _GDC_PROJECTS
        cohorts = set(_GDC_PROJECTS)
    except Exception:
        cohorts = set()

    want = toks(requirement_id)
    want_cohorts = want & cohorts
    best, best_n = None, 0
    for p in data:
        # Strip every suffix: "TCGA-LUAD.star_counts.tsv.gz" -> "TCGA-LUAD.star_counts"
        stem = p.name
        while "." in stem and len(stem.rsplit(".", 1)[-1]) <= 4:
            stem = stem.rsplit(".", 1)[0]
        distinctive = toks(stem) - _GENERIC_TOKENS
        file_cohorts = distinctive & cohorts
        content = distinctive - cohorts          # what the file IS, minus which cohort
        # The cohort is handled separately from the content because a requirement often
        # omits it ("gdc_clinical_biospecimen.tsv" for a file named
        # "TCGA-LUAD.gdc_clinical_biospecimen.tsv") — demanding it would miss the match. But
        # when the requirement DOES name a cohort it must agree, or a LUAD matrix would be
        # offered up for a LUSC request.
        if not content or not content <= want:
            continue
        if want_cohorts and file_cohorts and not (file_cohorts & want_cohorts):
            continue
        if len(content) > best_n:                # most specific match wins
            best, best_n = p, len(content)
    return best


class _DataProvider:
    """Wraps a Provider so every manifest carries the user's data files as pre-staged datasets.

    The user did not ask us to *fetch* their data — they gave it to us. So it is injected as a
    satisfied item (`status=staged`, `tier=user`) rather than provisioned, and `executor_inputs`
    then hands it to the Coder like any other staged file. The lake/browse path is untouched.
    """

    def __init__(self, inner: Provider, data_files: list[str]):
        self._inner = inner
        # Validation rejects blank CLI paths, but keep this boundary safe for direct API
        # callers too.  De-duplicate by resolved path so the same large file is not presented
        # to the executor twice under two references.
        self._data = []
        seen = set()
        for raw in data_files or []:
            if not str(raw).strip():
                continue
            path = Path(raw)
            key = str(path.resolve()) if path.exists() else str(path)
            if key not in seen:
                seen.add(key)
                self._data.append(path)

    def provision(self, req):
        # Requirements may describe already-provided files in ``unmet`` because it only sees
        # schema metadata and cannot know the Provider wrapper will inject local inputs.  Match
        # those requests against user basenames BEFORE calling the inner Provider, otherwise it
        # needlessly browses GDC and reports the supplied Xena matrix as missing.
        if self._data:
            keep, dropped = [], []
            for item in req.items:
                hit = None if item.in_catalog else _satisfied_by_user_data(item.id, self._data)
                (dropped.append((item, hit)) if hit else keep.append(item))
            # NOT self._log — __getattr__ forwards unknown names to the inner Provider and
            # would raise AttributeError if it has no such attribute. Resolve a logger safely.
            say = getattr(self._inner, "log", None) or (lambda m: None)
            for item, hit in dropped:
                say(f"  [PROVIDER] already provided — not fetching {item.id[:70]!r} "
                    f"(satisfied by {hit.name})")
            req.items = keep
        man = self._inner.provision(req)
        data_dir = self._inner.stage / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        have = {Path(p).name for p in man.staged_files()}
        for p in self._data:
            if p.name in have or not p.exists():
                continue
            # Requirements may echo a user-provided filename into ``unmet`` because it cannot
            # know the Provider wrapper will inject the file.  Once the file is present, remove
            # that bookkeeping-only unmet item so reports do not claim the user's matrix is
            # missing while it is actually staged and being analyzed.
            man.items = [i for i in man.items
                         if not (i.status == "unmet" and Path(i.id).name == p.name)]
            dest = data_dir / p.name
            if not dest.exists():
                shutil.copy2(p, dest)
            man.items.append(ProvisionedItem(
                id=p.stem, kind="dataset", status="staged", path=str(dest.resolve()),
                bytes=p.stat().st_size, tier="user", detail="user-provided data (by reference)"))
        return man

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _finish(run: ART.RunDir, results: list[dict], *, meta: dict,
            central_claim: Optional[dict], step1: Optional[dict],
            llm_fn: Optional[Callable], trace: ART.Trace) -> Path:
    """Write the summary, the report, and the ZIP — the shared deliverable tail."""
    from .summarizer import write_summary
    from . import report as REPORT
    write_summary(run, results, meta=meta, llm_fn=llm_fn)
    report_path = REPORT.assemble_report(run, results, central_claim=central_claim,
                                         meta=meta, step1=step1, llm_fn=llm_fn)
    pdf_path = REPORT.build_pdf(run, results, central_claim=central_claim, meta=meta, step1=step1)
    detailed = {}
    try:
        (run.root / "results.json").write_text(json.dumps(results, indent=2, default=str),
                                                encoding="utf-8")
        from . import onko_report as HLR
        generator_json = run.root / "generator" / "hypotheses.json"
        if generator_json.exists():
            # Close the record: executed verdicts land back on the hypotheses in a durable
            # artifact, so what was tested/supported/refuted survives the run. The generator's
            # own hypotheses.json stays immutable.
            try:
                from .refinement import write_back_verdicts
                wb = write_back_verdicts(generator_json, results)
                if wb:
                    trace(f"  verdict write-back  : {wb}")
            except Exception as exc:
                trace(f"  (verdict write-back skipped: {type(exc).__name__}: {exc})")
            detailed = HLR.assemble(generator_json, results,
                                    run.root / "report_detailed.md",
                                    run.root / "report_detailed.pdf", meta=meta)
    except Exception as exc:
        trace(f"  (detailed report skipped: {type(exc).__name__}: {exc})")
    zip_path = REPORT.build_zip(run)
    trace(f"  report            : {report_path}")
    if pdf_path:
        trace(f"  report (pdf)      : {pdf_path}")
    if detailed.get("md"):
        trace(f"  detailed report   : {detailed['md']}"
              + ("  (+ pdf)" if detailed.get("pdf") else ""))
    trace(f"  deliverable ZIP   : {zip_path}")
    return run.root


def _make_provider(stage_dir: str, data: list[str], *, offline: bool, llm_fn, trace) -> _DataProvider:
    inner = Provider(stage_dir, offline=offline, llm_fn=llm_fn, log=trace)
    return _DataProvider(inner, data)


# ── companion acquisition: the metadata a dataset cannot answer about itself ────────────
# A TCGA expression matrix is genes x barcodes and carries NO group labels. "Primary tumour
# vs solid tissue normal" is therefore unanswerable from the file the user supplied, and the
# agent has two ways to learn the split: decode barcode positions 14-15 (a convention), or
# fetch the sample-level table from GDC (the record). `db_resolver.gdc_resolve` already does
# the latter and is wired into the resolve chain — but it only fires when a Requirements item
# happens to name a TCGA project AND use clinical cues. Nothing notices that the USER'S OWN
# data is TCGA. So a run can proceed all the way to a differential-expression step with no
# group assignment, and the Coder invents one.
#
# This closes that: when the user's data looks like TCGA, fetch the companion clinical table
# BEFORE the inventory is built, so the table is visible to Requirements and the Executor as
# a normal staged input and the agent DERIVES the split rather than being told it.
_TCGA_BARCODE_RE = __import__("re").compile(
    r"\bTCGA-[0-9A-Z]{2}-[0-9A-Z]{4}-\d{2}[A-Z]?\b", __import__("re").IGNORECASE)


def _looks_like_tcga(path: Path, *, max_bytes: int = 65536) -> bool:
    """Does this file's HEADER carry TCGA sample barcodes? Header only — never values.

    Reading the first chunk keeps this cheap on a multi-GB matrix and keeps the sovereignty
    story intact: column names are schema, not data.
    """
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            return bool(_TCGA_BARCODE_RE.search(fh.read(max_bytes).split("\n", 1)[0]))
    except Exception:
        return False


def _infer_tcga_project(data: list[str], prompt: str) -> Optional[str]:
    """The TCGA project code for the user's data, from the FILENAME then the prompt.

    Deliberately not from the barcodes: a barcode encodes the tissue source site, not the
    project, and the TSS->project mapping is a separate table. Guessing LUAD from a `-38-`
    site code would be a fabrication. Filename and prompt are the two places the user has
    actually stated it.
    """
    from .db_resolver import _GDC_PROJECTS, _TCGA_PROJ_RE
    for hay in [Path(p).name for p in (data or [])] + [prompt or ""]:
        m = _TCGA_PROJ_RE.search(hay or "")
        if m and m.group(1).lower() in _GDC_PROJECTS:
            return m.group(1).upper()
    return None


def _acquire_companion_clinical(data: list[str], prompt: str, *, offline: bool,
                                trace) -> list[str]:
    """Fetch the GDC sample-level clinical table for the user's TCGA data. Returns new paths.

    Saved NEXT TO the user's own data file, so the cohort and its metadata live together and
    a second run reuses the download instead of re-fetching.

    Returns [] and says why on every failure path. It must never raise: the companion table
    makes the run better, and its absence must be visible in the log rather than fatal.
    """
    paths = [Path(p) for p in (data or []) if Path(p).is_file()]
    if not paths:
        return []
    if offline:
        trace("  [COMPANION] offline — skipping GDC clinical acquisition")
        return []

    tcga = [p for p in paths if _looks_like_tcga(p)]
    if not tcga:
        return []
    project = _infer_tcga_project(data, prompt)
    if not project:
        trace("  [COMPANION] data carries TCGA barcodes but no project code is stated in the "
              "filename or the prompt — cannot pick a GDC cohort, not guessing from barcodes")
        return []

    dest_dir = tcga[0].parent
    existing = dest_dir / f"TCGA-{project}.gdc_clinical_biospecimen.tsv"
    if existing.is_file() and existing.stat().st_size > 0:
        trace(f"  [COMPANION] reusing {existing.name} ({existing.stat().st_size:,} bytes)")
        return [str(existing)]

    # Phrased to satisfy _pick_gdc_project, which requires a GDC-scope cue, a clinical cue,
    # and a project code all present. Passing a hand-built string rather than relying on the
    # model to phrase it is the point: this path must not depend on prompt wording.
    requirement = (f"TCGA-{project} clinical and biospecimen metadata from the GDC Data "
                   f"Portal, sample type per sample barcode (primary tumour vs solid tissue "
                   f"normal), vital status and stage")
    trace(f"  [COMPANION] user data is TCGA-{project}; fetching sample-level clinical "
          f"metadata from GDC -> {dest_dir}")
    try:
        from . import db_resolver as DBR
        res = DBR.gdc_resolve(requirement, dest_dir, log=trace)
    except Exception as e:                       # never fatal, always visible
        trace(f"  [COMPANION] GDC acquisition raised {type(e).__name__}: {e}")
        return []
    if res is None:
        trace("  [COMPANION] gdc_resolve declined the requirement (not GDC-servable)")
        return []
    if not res.ok or not res.path:
        trace(f"  [COMPANION] GDC acquisition FAILED: {res.detail} — the run continues, but "
              f"any tumour-vs-normal split must come from barcode decoding, not the record")
        return []
    trace(f"  [COMPANION] {res.detail}")
    return [str(res.path)]


def _process(hyps: list[dict], prov, trace, *, run, llm_fn, central_claim: str,
             data_inventory: str, step1_result: str, user_prompt: str,
             exec_kw: dict, source_paper=None) -> list[dict]:
    """Run the shared spine over a list of hypotheses. Registers + traces each."""
    from . import demo_pipeline as DP
    from . import generator as GEN
    siblings = [str(h.get("statement", "")) for h in hyps]
    results = []
    for i, h in enumerate(hyps, 1):
        run.register(i, str(h.get("id", "") or f"h{i}"), str(h.get("statement", "")),
                     h.get("overall_score"))
        # A generator artifact per hypothesis, so the report/chain see the same shape as mode 1.
        ex = GEN.rank_and_extract([h], top_k=1)[0]
        ex.rank = i
        GEN.write_artifact(run, ex, guard_summary="n/a", generator_desc="mode 2/3 hypothesis")
        res = DP.process_one(h, prov, trace, i, len(hyps), llm_fn, run=run,
                             central_claim=central_claim, sibling_statements=siblings,
                             data_inventory=data_inventory, step1_result=step1_result,
                             user_prompt=user_prompt, source_paper=source_paper, **exec_kw)
        results.append(res)

    # The CLOSED LOOP (opt-in, BIOEXEC_REFINE_ROUNDS>0): refuted/ambiguous verdicts flow back
    # into a refine step with the actual DE evidence in the prompt, and each revision re-runs
    # the FULL spine above — same requirements, provisioning, execution, verdict discipline.
    from . import refinement as REFINE
    if REFINE.refine_rounds() > 0:
        def _rerun(h: dict, i: int, total: int) -> dict:
            run.register(i, str(h.get("id", "") or f"h{i}"), str(h.get("statement", "")),
                         h.get("overall_score"))
            ex = GEN.rank_and_extract([h], top_k=1)[0]
            ex.rank = i
            GEN.write_artifact(run, ex, guard_summary="n/a",
                               generator_desc=f"refinement iteration {h.get('iteration', 1)}")
            return DP.process_one(h, prov, trace, i, total, llm_fn, run=run,
                                  central_claim=central_claim, sibling_statements=siblings,
                                  data_inventory=data_inventory, step1_result=step1_result,
                                  user_prompt=user_prompt, source_paper=source_paper, **exec_kw)
        results = REFINE.run_refinement(hyps, results, llm_fn=llm_fn,
                                        process_fn=_rerun, trace=trace)
    return results


# ── Mode 2: Paper + Data ───────────────────────────────────────────────────────────────
def run_paper_data(*, paper: str | list[str], data: list[str], prompt: str = "",
                   supplement: list[str] | None = None,
                   out_dir: str, stage_dir: str, backend: Optional[str], model: Optional[str],
                   top_k: int = 5, stamp: Optional[str] = None, offline: bool = False,
                   execute: bool = True, exec_timeout: float = 300.0,
                   max_code_retries: int = 3, model_profile: str = "dry_run",
                   generator_config: Optional[str] = None, quiet: bool = False) -> Path:
    """Mode 2: test the paper's own claim on the user's data (step-1), then derive + test."""
    from . import generator as GEN

    run = ART.RunDir(Path(out_dir) / "paper+data", stamp=stamp)
    run.root.mkdir(parents=True, exist_ok=True)
    trace = ART.Trace(run.master_log, echo=not quiet)
    explicit_model = model  # None unless the caller chose one; roles drive when unset
    llm_fn, model, backend_desc = _setup_llm(backend, model)
    exec_kw = dict(execute=execute, exec_model=(model if explicit_model else None),
                   exec_timeout=exec_timeout, max_code_retries=max_code_retries)

    # BEFORE the inventory and before the step-1 anchor — the anchor tests the paper's claim
    # on the user's data, and on a TCGA cohort that claim usually needs the group labels the
    # matrix does not carry.
    data = list(data) + _acquire_companion_clinical(data, prompt, offline=offline, trace=trace)

    inv_block = INV.schema_only_block(INV.describe_all(data))
    prov = _make_provider(stage_dir, data, offline=offline, llm_fn=llm_fn, trace=trace)

    papers = [paper] if isinstance(paper, str) else list(paper)
    if not papers:
        raise ValueError("paper+data requires at least one paper")
    primary_paper = papers[0]

    trace.rule(f"MODE 2 · PAPER + DATA\nrun_{run.stamp}")
    trace(f"  paper   : {', '.join(papers)}")
    trace(f"  data    : {', '.join(data)}")
    trace(f"  our LLM : {backend_desc}")

    # Central claim + the STEP-1 ANCHOR (gates nothing).
    central_claim = ST.extract_central_claim(primary_paper, llm_fn=llm_fn)
    from . import literature as LIT
    source_paper = LIT.SourcePaper(
        stem=Path(primary_paper).stem,
        claim_text=central_claim.statement if central_claim.known else "")
    step1 = None
    if central_claim.known:
        trace("")
        trace("  -- STEP 1  the paper's OWN claim, tested on your data (gates nothing) " + "-" * 5)
        trace(f"    claim: {central_claim.statement[:200]}")
        anchor = {"id": "step1", "statement": central_claim.statement,
                  "domain": "paper claim", "agent": "step-1 anchor"}
        with ART_timed(run, "step1"):
            step1 = _run_anchor(anchor, prov, trace, run, llm_fn, inv_block, prompt, exec_kw,
                                source_paper=source_paper)
        trace(f"    -> step-1 result: {step1.get('status', 'n/a').upper()} "
              f"(recorded; generation proceeds regardless)")

    # Generate from the paper — WITH the dataset in view. The generator receives the
    # schema-only inventory of the user's data plus the step-1 anchor outcome (the paper's
    # own claim tested on this data), so hypotheses are proposed FOR this cohort rather
    # than for an imagined one, and a failed anchor is a stated prior instead of a secret.
    from . import generator as GEN2  # noqa: F811
    trace("")
    trace("  -- GENERATION (from the paper, dataset schema in view) " + "-" * 8)
    context_note = inv_block or ""
    if step1 is not None:
        context_note += (
            "\n\nSTEP-1 ANCHOR RESULT — the paper's central claim was already tested on this "
            f"dataset: status={step1.get('status', 'n/a')}. "
            f"Rationale: {str(step1.get('rationale', ''))[:300]}\n"
            "Treat this as an observed prior: if the claim failed here, hypotheses that "
            "assume it holds on this dataset must say so explicitly.")
    if prompt:
        context_note += f"\n\nUSER INSTRUCTIONS: {str(prompt)[:1000]}"
    gen_dir = Path(out_dir) / "paper+data" / f"run_{run.stamp}" / "generator"
    try:
        with ART_timed(run, "generator"):
            hyp_json, _guard = GEN2.generate(papers, gen_dir, model_profile=model_profile,
                                             config=generator_config, log=trace,
                                             context_note=context_note or None,
                                             supplement=supplement)
        hyps = GEN2.load_hypotheses(hyp_json)
    except Exception as e:
        trace(f"  generation failed: {type(e).__name__}: {e}")
        return _finish(run, [step1] if step1 else [], meta=_meta("paper+data", backend_desc,
                       top_k, central_claim, papers, data, prompt),
                       central_claim=central_claim.to_dict(), step1=step1, llm_fn=llm_fn, trace=trace)

    ST.annotate(hyps, central_claim, llm_fn=llm_fn)
    # Measure the evidence before ranking. `source_paper` is what keeps the paper's own group
    # out of its own corroboration — without it the paper would cite itself as independent
    # support and the literature axis would be worthless.
    from . import grounded_score as GS
    trace("")
    trace("  -- EVIDENCE GROUNDING (measuring what the critic guessed) " + "-" * 5)
    ctx = GS.context(llm_fn=llm_fn, offline=offline, log=trace,
                     source_paper=source_paper
                     ) if llm_fn is not None else None
    # `ground=llm_fn is not None` keeps the deterministic rehearsal deterministic: with
    # `--backend stub` / `--model-profile dry_run` there is no model, the literature half would
    # be skipped anyway, and letting feasibility reorder the ranking by what happens to be
    # mounted on this node would make a rehearsal irreproducible across machines.
    extracted, dropped = GEN2.ground_and_select(hyps, top_k=top_k,
                                                weights=GEN2.SELECTION_WEIGHTS, gate=True,
                                                diversify_claims=True,
                                                ground=llm_fn is not None, ctx=ctx, log=trace)
    kept = [ex.raw for ex in extracted]
    trace(f"  selected {len(kept)} of {len(hyps)} (dropped {len(dropped)} not testable)")
    covered_claims = sorted({str(cid) for h in kept for cid in h.get("source_claim_ids", [])})
    trace(f"  claim portfolio: {len(covered_claims)} distinct source claim(s) covered"
          + (f" — {', '.join(covered_claims)}" if covered_claims else " — NONE"))

    results = _process(kept, prov, trace, run=run, llm_fn=llm_fn,
                       central_claim=central_claim.statement, data_inventory=inv_block,
                       step1_result=f"{step1.get('status')}" if step1 else "",
                       user_prompt=prompt, exec_kw=exec_kw, source_paper=source_paper)
    meta = _meta("paper+data", backend_desc, top_k, central_claim, papers, data, prompt)
    return _finish(run, results, meta=meta, central_claim=central_claim.to_dict(),
                   step1=step1, llm_fn=llm_fn, trace=trace)


# ── Mode 3: Data + Prompt ──────────────────────────────────────────────────────────────
def run_data_prompt(*, data: list[str], prompt: str, out_dir: str, stage_dir: str,
                    backend: Optional[str], model: Optional[str], top_k: int = 5,
                    stamp: Optional[str] = None, offline: bool = False, execute: bool = True,
                    exec_timeout: float = 300.0, max_code_retries: int = 3,
                    model_profile: str = "dry_run", generator_config: Optional[str] = None,
                    quiet: bool = False) -> Path:
    """Mode 3: classify the prompt's intent (with data in view) and route to the right agent."""
    from . import generator as GEN

    run = ART.RunDir(Path(out_dir) / "data+prompt", stamp=stamp)
    run.root.mkdir(parents=True, exist_ok=True)
    trace = ART.Trace(run.master_log, echo=not quiet)
    explicit_model = model  # None unless the caller chose one; roles drive when unset
    llm_fn, model, backend_desc = _setup_llm(backend, model)
    exec_kw = dict(execute=execute, exec_model=(model if explicit_model else None),
                   exec_timeout=exec_timeout, max_code_retries=max_code_retries)

    # BEFORE the inventory. A companion table added afterwards is invisible to Requirements
    # and to intent classification — the same ordering bug that once staged DepMap cell lines
    # for a TCGA question, because the user's data was appended after the acquisition brief.
    data = list(data) + _acquire_companion_clinical(data, prompt, offline=offline, trace=trace)

    inv_block = INV.schema_only_block(INV.describe_all(data))
    prov = _make_provider(stage_dir, data, offline=offline, llm_fn=llm_fn, trace=trace)

    decision = INTENT.classify(prompt, inventory=inv_block, llm_fn=llm_fn)
    trace.rule(f"MODE 3 · DATA + PROMPT\nrun_{run.stamp}")
    trace(f"  data    : {', '.join(data)}")
    trace(f"  prompt  : {prompt}")
    trace(f"  intent  : {decision.intent.value.upper()}  ({decision.reason})")
    trace(f"  our LLM : {backend_desc}")

    if decision.intent == INTENT.Intent.QUESTION:
        hyps = _generate_from_prompt(prompt, inv_block, out_dir, run, llm_fn, top_k,
                                     model_profile, generator_config, trace, offline=offline)
    elif decision.intent == INTENT.Intent.TASK:
        hyps = [_task_hypothesis(prompt)]
    else:  # HYPOTHESIS — passes the same gate + scoring as a generated one
        hyps = [_prompt_hypothesis(prompt)]
        # No source paper here — the hypothesis is the user's own, so every published paper is
        # independent of it and nothing needs excluding.
        from . import grounded_score as GS
        _, dropped = GEN.ground_and_select(hyps, top_k=top_k, weights=GEN.SELECTION_WEIGHTS,
                                           gate=True, log=trace, ground=llm_fn is not None,
                                           ctx=GS.context(llm_fn=llm_fn, offline=offline,
                                                          log=trace) if llm_fn else None)
        if dropped:
            trace("  the user hypothesis did NOT pass the testability gate — reported, not run")

    results = _process(hyps, prov, trace, run=run, llm_fn=llm_fn, central_claim="",
                       data_inventory=inv_block, step1_result="", user_prompt=prompt,
                       exec_kw=exec_kw)
    meta = _meta("data+prompt", backend_desc, top_k, None, "", data, prompt)
    meta["intent"] = decision.to_dict()
    return _finish(run, results, meta=meta, central_claim=None, step1=None,
                   llm_fn=llm_fn, trace=trace)


# ── helpers ────────────────────────────────────────────────────────────────────────────
def _run_anchor(hyp: dict, prov, trace, run, llm_fn, inv_block: str, user_prompt: str,
                exec_kw: dict, source_paper=None) -> dict:
    """Run one hypothesis (the step-1 claim) through the spine, off the main hypothesis index."""
    from . import demo_pipeline as DP
    # idx 0 keeps it out of the h1..hN ranking; it is the anchor, not a ranked hypothesis.
    # Give the non-ranked anchor the active RunDir so its executor log and Ralph journal land
    # under this timestamped run (exec/h0.log and exec/h0.ralph.json). RunDir deliberately has
    # no rank-0 ChainEntry, so the anchor remains outside the h1..hN hypothesis ranking.
    return DP.process_one(hyp, prov, trace, 0, 1, llm_fn, run=run,
                          central_claim="", data_inventory=inv_block,
                          user_prompt=user_prompt, source_paper=source_paper, **exec_kw)


def _prompt_hypothesis(prompt: str) -> dict:
    """A user-supplied hypothesis as a hypothesis dict — same shape a generated one has."""
    return {"id": "user_hyp", "statement": prompt.strip(), "domain": "user hypothesis",
            "agent": "user", "predictions": [prompt.strip()],
            # neutral middle scores so it neither jumps nor sinks the ranking on arrival
            "falsifiability_score": 0.6, "specificity_score": 0.6, "feasibility_score": 0.6,
            "novelty_score": 0.5, "support_score": 0.5, "risk_score": 0.4, "overall_score": 0.55}


def _task_hypothesis(prompt: str) -> dict:
    """A TASK as a single computational 'hypothesis' the Executor runs directly.

    It carries the imperative as its experiment_plan so Requirements triages it computational
    and the Executor runs it as one step — there is no claim to be for or against.
    """
    return {"id": "user_task", "statement": f"Task: {prompt.strip()}", "domain": "user task",
            "agent": "user", "experiment_plan": [prompt.strip()], "overall_score": 0.5}


def _generate_from_prompt(prompt: str, inv_block: str, out_dir: str, run, llm_fn, top_k: int,
                          model_profile: str, generator_config: Optional[str], trace,
                          *, offline: bool = False) -> list[dict]:
    """QUESTION intent: seed the Generator with the prompt + data inventory (no paper).

    A synthetic 'paper' is written from the prompt and the schema inventory (values never
    included), so the existing generator runs unchanged. Its hypotheses then flow through the
    same select + spine as every other mode.
    """
    from . import generator as GEN
    seed = (f"Research question: {prompt.strip()}\n\n"
            f"Available data (schema only):\n{inv_block}\n\n"
            f"Generate specific, testable hypotheses that this data could decide.")
    gen_dir = Path(out_dir) / "data+prompt" / f"run_{run.stamp}" / "generator"
    gen_dir.mkdir(parents=True, exist_ok=True)
    seed_file = gen_dir / "seed_prompt.txt"
    seed_file.write_text(seed)
    try:
        with ART_timed(run, "generator"):
            hyp_json, _g = GEN.generate([str(seed_file)], gen_dir, model_profile=model_profile,
                                        config=generator_config, log=trace)
        hyps = GEN.load_hypotheses(hyp_json)
        from . import grounded_score as GS
        extracted, _ = GEN.ground_and_select(hyps, top_k=top_k, weights=GEN.SELECTION_WEIGHTS,
                                             gate=True, log=trace, ground=llm_fn is not None,
                                             ctx=GS.context(llm_fn=llm_fn, offline=offline,
                                                            log=trace) if llm_fn else None)
        return [ex.raw for ex in extracted] or [_prompt_hypothesis(prompt)]
    except Exception as e:
        trace(f"  generation from prompt failed ({type(e).__name__}); "
              f"falling back to the prompt as a single hypothesis")
        return [_prompt_hypothesis(prompt)]


def _meta(mode: str, backend_desc: str, top_k: int, central_claim, paper: str | list[str],
          data: list[str], prompt: str) -> dict:
    cmd = f"bioexec --mode {mode}"
    papers = [paper] if isinstance(paper, str) else list(paper or [])
    for item in papers:
        cmd += f" --paper {item}"
    for d in data:
        cmd += f" --data {d}"
    if prompt:
        cmd += f" --prompt {prompt!r}"
    m = {"mode": mode, "backend": backend_desc, "top_k": top_k, "git_sha": ART.git_sha(),
         "command": cmd}
    if central_claim is not None:
        m["central_claim"] = central_claim.to_dict()
    return m


def ART_timed(run: ART.RunDir, name: str):
    """Time a stage against the run-installed tree (so mode spans and process_one's spans share
    one tree), a no-op when no timer is installed — modes may run bare in tests."""
    from .. import instrument
    return instrument.timed(name)
