"""Tests for the demo pipeline's fragile seams.

Focused on the one place a number escapes GENERATED code into a verdict: the METRICS_JSON
channel. A stub rehearsal showed the original extractor matching the Coder's own prompt —
the run log echoes the prompt, and the prompt necessarily contains the literal marker. It
then tried to parse an English sentence as JSON.

That bug would have survived into a paid run and produced a confident-looking failure. These
tests pin the guards so it cannot come back, and they run offline with synthetic logs shaped
like real ones.
"""
from __future__ import annotations

import json
import os
import sys

from .demo_pipeline import extract_metrics_from_text, _normalize_executor_metrics
from .resources import ProvisionManifest

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


# A log shaped like the real one: prompt echo (containing the marker!) then real stdout.
_PROMPT_ECHO = """
[PLANNER] 1 step(s):
  [CODER] attempt 1/3
  ─────────────────────────────────────────────────────
  print a one-line summary for a human, then print exactly one line starting with
  `METRICS_JSON:` followed by a compact JSON object containing: n_found, mean_tau
  ─────────────────────────────────────────────────────
"""

_GOOD_STDOUT = """
  [EXECUTOR] running...
  [EXECUTOR] ✓  stdout:
    Profiled 5 genes across GTEx and HPA.
    METRICS_JSON: {"n_found": 5, "n_tissue_restricted": 1, "mean_tau": 0.42}
  [VERIFIER] process check OK
"""


def _run() -> int:
    # ── the regression that motivated this file ────────────────────────────────
    m, err = extract_metrics_from_text(_PROMPT_ECHO)
    check("prompt echo alone yields NO metrics (the original bug)", m == {} and bool(err),
          f"got {m!r} err={err!r}")
    check("…and the reason names the missing stdout line", "never emitted" in err, err)

    m, err = extract_metrics_from_text(_PROMPT_ECHO + _GOOD_STDOUT)
    check("real stdout wins over the prompt echo", err == "" and m.get("n_found") == 5,
          f"got {m!r} err={err!r}")
    check("all emitted fields survive", m.get("mean_tau") == 0.42 and
          m.get("n_tissue_restricted") == 1, str(m))

    # ── marker must start the line ─────────────────────────────────────────────
    midline = """
  [EXECUTOR] ✓  stdout:
    here is the METRICS_JSON: {"n_found": 9} embedded mid-sentence
  [VERIFIER] ok
"""
    m, err = extract_metrics_from_text(midline)
    check("marker mid-line inside stdout is NOT accepted", m == {}, str(m))

    # ── malformed payloads fail loudly, never silently ─────────────────────────
    bad = """
  [EXECUTOR] ✓  stdout:
    METRICS_JSON: not json at all
  [VERIFIER] ok
"""
    m, err = extract_metrics_from_text(bad)
    check("non-JSON payload is an error, not an empty success", m == {} and "not valid JSON" in err,
          err)

    trailing = """
  [EXECUTOR] ✓  stdout:
    METRICS_JSON: prefix junk {"n_found": 3} suffix junk
  [VERIFIER] ok
"""
    m, err = extract_metrics_from_text(trailing)
    check("embedded JSON object is recovered from a noisy line", m.get("n_found") == 3, str(m))

    # ── last emission wins (a retry supersedes an earlier attempt) ─────────────
    twice = _GOOD_STDOUT + """
  [EXECUTOR] ✓  stdout:
    METRICS_JSON: {"n_found": 7}
  [VERIFIER] ok
"""
    m, err = extract_metrics_from_text(twice)
    check("a later successful attempt supersedes the earlier one", m.get("n_found") == 7, str(m))

    check("empty log is a clean failure", extract_metrics_from_text("")[0] == {})

    # ── mode H fallback: multi-line (pretty-printed) JSON, marker still at line start ──────
    pretty = """
  [EXECUTOR] ✓  stdout:
    FIMO + tau + Mann-Whitney complete.
    METRICS_JSON: {
      "n_total": 812,
      "n_brain": 340,
      "tau_HES6": 0.71,
      "p_value": 0.0031
    }
  [VERIFIER] ok
"""
    m, err = extract_metrics_from_text(pretty)
    check("multi-line pretty-printed JSON after the marker is recovered (mode H)",
          err == "" and m.get("n_total") == 812 and m.get("p_value") == 0.0031, f"{m!r} {err!r}")

    # guard 2 still holds for the new tier: a mid-line mention must NOT be treated as a real
    # emission even when what follows would otherwise balance-parse as JSON across lines.
    midline_multiline = """
  [EXECUTOR] ✓  stdout:
    the required METRICS_JSON: format was not achieved; here is a dict anyway
    {
      "n_found": 9
    }
  [VERIFIER] ok
"""
    m, err = extract_metrics_from_text(midline_multiline)
    check("mid-line mention is still rejected even with the multi-line fallback active",
          m == {}, str(m))

    # unterminated pretty JSON (truncated stdout) fails loudly, not silently
    truncated = """
  [EXECUTOR] ✓  stdout:
    METRICS_JSON: {
      "n_found": 4,
"""
    m, err = extract_metrics_from_text(truncated)
    check("truncated multi-line JSON is an error, not an empty success",
          m == {} and "not valid JSON" in err, err)

    # ── normalisation into the judge's existing contract ───────────────────────
    man = ProvisionManifest(hypothesis_id="h1")
    man.genes_resolved = {"ABCB9": "ENSG1", "HMX1": "ENSG2"}
    man.genes_rejected = ["ERK"]
    # This assertion is about model-authored provenance, so select a model backend explicitly.
    # A developer's .env may intentionally default to the rehearsal stub; inheriting that
    # unrelated choice made this test configuration-dependent.
    _saved_provenance_env = {k: os.environ.get(k)
                             for k in ("EXECUTOR_LLM_BACKEND", "EXECUTOR_LLM")}
    os.environ["EXECUTOR_LLM_BACKEND"] = "openrouter"
    os.environ["EXECUTOR_LLM"] = "openai/test-model"
    norm = _normalize_executor_metrics(
        {"n_found": 2, "n_tissue_restricted": 1, "n_ubiquitous": 1, "mean_tau": 0.5,
         "per_gene": {"ABCB9": {"tau": 0.9, "classification": "tissue_restricted",
                                "max_tissue": "Testis"},
                      "HMX1": {"tau": 0.1, "class": "ubiquitous", "max_tissue": "Liver"}},
         "agreement_rate": 1.0}, man)
    check("normalised into the judge's sources.gtex shape", "gtex" in norm.get("sources", {}))
    check("per-gene detail survives", norm["sources"]["gtex"]["per_gene"]["ABCB9"]["tau"] == 0.9)
    check("the alternate 'class' key is accepted as classification",
          norm["sources"]["gtex"]["per_gene"]["HMX1"]["classification"] == "ubiquitous")
    check("rejected genes are carried through, not dropped",
          norm["genes_rejected"] == ["ERK"])
    check("provenance records that a model produced this",
          "generated code" in norm.get("produced_by", ""))
    check("agreement_rate lands where the judge looks for it",
          norm["concordance"]["agreement_rate"] == 1.0)
    check("missing optional fields stay absent rather than invented",
          _normalize_executor_metrics({"n_found": 1}, man).get("concordance") is None)
    for _key, _value in _saved_provenance_env.items():
        if _value is None:
            os.environ.pop(_key, None)
        else:
            os.environ[_key] = _value

    # ── the rehearsal stub: load-bearing, so pin its dispatch ───────────────────
    from ..loop import llm as L

    catalog = ("[0] parse_vcf\n    tags: variant\n"
               "[1] gtex_profiles\n    tags: expression\n"
               "[2] summarize\n    tags: expression\n")
    idx = L._complete_stub("Return ONLY a JSON list of integer indices\n" + catalog,
                           "m", 0.0, None)
    check("stub retriever picks the expression tools, not scraped integers",
          sorted(json.loads(idx)) == [1, 2], idx)

    plan = L._complete_stub("TASK:\nProfile ABCB9 across tissues\nmore text", "m", 0.0,
                            "You are a task decomposition expert.")
    check("stub planner returns exactly one step", len(json.loads(plan)) == 1, plan)

    code = L._complete_stub("write code", "m", 0.0,
                            "…from expression_tools import gtex_profiles…")
    check("stub coder emits a real expression script", "gtex_profiles(" in code, code[:80])
    check("stub coder emits the METRICS_JSON contract", "METRICS_JSON: " in code)
    check("stub coder does NOT reimplement the statistic", "def tau" not in code)

    check("unrecognised prompts still fall back to the primes script",
          "is_prime" in L._complete_stub("something else", "m", 0.0, None))

    prev = os.environ.get("EXECUTOR_LLM_BACKEND")
    os.environ["EXECUTOR_LLM_BACKEND"] = "stub"
    from .demo_pipeline import _produced_by
    check("stub provenance is stamped on metrics", "stub" in _produced_by().lower())
    check("stub-produced metrics carry the stamp",
          "stub" in _normalize_executor_metrics({"n_found": 1}, man)["produced_by"].lower())
    os.environ["EXECUTOR_LLM_BACKEND"] = "openrouter"
    os.environ["EXECUTOR_LLM"] = "moonshotai/kimi-k3"
    check("a real backend names the model instead", "kimi-k3" in _produced_by())
    check("…and is not labelled a stub", "stub" not in _produced_by().lower())
    os.environ.pop("EXECUTOR_LLM", None)
    if prev is None:
        os.environ.pop("EXECUTOR_LLM_BACKEND", None)
    else:
        os.environ["EXECUTOR_LLM_BACKEND"] = prev

    # ── the executor task prompt must RENDER (regression) ────────────────────────
    # It is an f-string containing JSON examples; an unescaped `{"src":"hda"}` made Python read
    # it as a format specifier and `derive_executor_task` raised ValueError — which killed EVERY
    # --execute run at stage 3, live, with no offline test catching it. Render it here.
    from .demo_pipeline import derive_executor_task
    from .resources import ResourceRequest as _RR
    _req = _RR(hypothesis_id="h", statement="S", testable_claim="C")
    _req.genes = ["KIF3A"]
    _req.analysis_plan = ["step one", "step two"]
    try:
        _task = derive_executor_task(_req, ProvisionManifest(hypothesis_id="h"))
        _rendered = True
    except Exception as _e:                                  # ValueError from a bad f-string spec
        _task, _rendered = "", False
        print(f"       derive_executor_task raised: {type(_e).__name__}: {_e}")
    check("the executor task prompt renders (no f-string format-spec crash)", _rendered)
    check("  …the Galaxy data-input example survives escaping",
          '{"src": "hda", "id": ds_id}' in _task)
    check("  …the METRICS_JSON contract is present", "METRICS_JSON" in _task)
    check("  …Galaxy discovery is offered, and it is not expression-hardwired",
          "galaxy_find_tool" in _task and "normal-tissue expression data" not in _task)
    check("  …the Bio.motifs fallback is offered for motif/PWM scanning "
          "(no FIMO/MOODS/Galaxy MEME tool reliably available)",
          "from Bio import motifs" in _task and "pssm.search" in _task)
    check("  …an available/supported claim must be backed by n_analyzed>0 in the same object "
          "(Task #18 — prevents the h4 shape at generation time, not just at the guard)",
          "n_analyzed" in _task and "never available:true" in _task)

    # ── mode H retry-nudge: run_executor_stage retries once on a contract miss ─────────────
    import asyncio
    import tempfile
    from pathlib import Path as _Path
    from .demo_pipeline import run_executor_stage
    from ..loop import runner as _runner_mod

    tmp = _Path(tempfile.mkdtemp(prefix="bioexec_test_"))
    _req2 = _RR(hypothesis_id="h", statement="S", testable_claim="C")
    _man2 = ProvisionManifest(hypothesis_id="h")

    orig_run = _runner_mod.run
    calls = {"n": 0}

    async def _fake_run_misses_then_succeeds(task, *, files=None, max_code_retries=3,
                                              model=None, timeout=45.0, local=False,
                                              skip_planner=False, sys_path=None, log_path=None,
                                              libraries=None, workspace_dir=None):
        calls["n"] += 1
        p = _Path(log_path) if log_path else tmp / f"call{calls['n']}.log"
        if calls["n"] == 1:
            p.write_text("[EXECUTOR] ✓  stdout:\n"
                         "  computed the enrichment but forgot to print the metrics line\n"
                         "[VERIFIER] ok\n")
        else:
            p.write_text('[EXECUTOR] ✓  stdout:\n'
                         '  METRICS_JSON: {"n": 42, "p_value": 0.01}\n'
                         '[VERIFIER] ok\n')
        return p

    _runner_mod.run = _fake_run_misses_then_succeeds
    try:
        traced = []
        metrics, log_ref, err = run_executor_stage(
            _req2, _man2, traced.append, model="test-model", timeout=5.0,
            max_code_retries=1, log_path=tmp / "h1.log")
    finally:
        _runner_mod.run = orig_run

    check("Ralph retries once on a contract miss", calls["n"] == 2, calls)
    check("Ralph recovers real metrics", err == "" and metrics.get("n") == 42,
          f"{metrics!r} {err!r}")
    check("the Ralph retry is visible in the trace", any("[RALPH] round 2" in t for t in traced), traced)
    check("the Ralph journal is stored beside the run-local executor log",
          (tmp / "h1.ralph.json").is_file())

    # If the retry ALSO misses the contract, the original (first-attempt) result is kept, not
    # silently dropped, and the caller is not left with a crash.
    calls2 = {"n": 0}

    async def _fake_run_always_misses(task, *, files=None, max_code_retries=3, model=None,
                                       timeout=45.0, local=False, skip_planner=False,
                                       sys_path=None, log_path=None, libraries=None,
                                       workspace_dir=None):
        calls2["n"] += 1
        p = _Path(log_path) if log_path else tmp / f"nvr{calls2['n']}.log"
        p.write_text(f"[EXECUTOR] ✓  stdout:\n  attempt {calls2['n']}, still no metrics "
                     f"line\n[VERIFIER] ok\n")
        return p

    _runner_mod.run = _fake_run_always_misses
    try:
        metrics3, log_ref3, err3 = run_executor_stage(
            _req2, _man2, lambda *a: None, model="test-model", timeout=5.0,
            max_code_retries=1, log_path=tmp / "h2.log")
    finally:
        _runner_mod.run = orig_run

    check("exactly one retry is attempted, not an unbounded loop", calls2["n"] == 2, calls2)
    check("a persistent contract miss still returns a clean error, not a crash",
          metrics3 == {} and bool(err3), f"{metrics3!r} {err3!r}")

    # ── build_executor_brief: the EXECUTOR-side half of the Task #25 schema-note wiring ──
    # (the Provider-side half — provider.py's acquisition-loop call — is tested separately in
    # test_provider.py). This is the exact code process_one() runs at STAGE 3: real staged
    # ProvisionedItem paths -> literature.build_brief(staged_paths=...) -> a schema note.
    print("\n== build_executor_brief (STAGE 3 brief-construction wiring) ==")
    from .demo_pipeline import build_executor_brief
    from .resources import ProvisionedItem as _PI
    import gzip as _gzip

    gct_path = tmp / "gtex_median_tpm.gct.gz"
    with _gzip.open(gct_path, "wt") as fh:
        fh.write("#1.2\n56200\t54\n")
        fh.write("Name\tDescription\tBrain - Cortex\tBrain - Cerebellum\n")
        fh.write("ENSG00000141510.16\tTP53\t12.3\t8.1\n")
    man_staged = ProvisionManifest(hypothesis_id="h", items=[
        _PI(id="gtex", kind="dataset", status="staged", path=str(gct_path),
           bytes=gct_path.stat().st_size)])
    req3 = _RR(hypothesis_id="h", statement="S", testable_claim="TP53 expression in brain regions")

    brief, stripped, err = build_executor_brief(
        req3, {}, man_staged, lambda p: "Read the file and compute per-region means.")
    check("a real staged file's REAL columns reach the brief (Task #25 fix, executor side)",
          err == "" and "Brain - Cortex" in brief and "Brain - Cerebellum" in brief)
    check("no llm_fn -> empty brief, no error (matches build_brief's own contract)",
          build_executor_brief(req3, {}, man_staged, None) == ("", [], ""))

    class _BadManifest:
        """man.items is None -- build_executor_brief must degrade, not raise, on a malformed
        manifest (e.g. a partially-constructed one from an upstream failure)."""
        hypothesis_id = "h"
        items = None
    err_brief, err_stripped, err_msg = build_executor_brief(
        req3, {}, _BadManifest(), lambda p: "text")
    check("a broken manifest degrades to an empty brief + a named error, never raises",
          err_brief == "" and err_stripped == [] and bool(err_msg))

    print(f"\n{_total - _failures}/{_total} passed"
          + ("" if not _failures else f"  — {_failures} FAILURE(S)"))
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(_run())
