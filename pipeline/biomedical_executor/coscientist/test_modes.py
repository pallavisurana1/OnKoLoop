"""Contract for modes 2 and 3 (HYP-25, HYP-26, HYP-27).

The load-bearing assertions, one per ticket:
  * HYP-25 — the Step-1 anchor runs and its result is recorded, and a NOT-VALIDATED step-1 does
    NOT stop the run (that failure is a finding; stopping would hide it).
  * HYP-26 — per-hypothesis routing: `data_sufficiency` is decided with the schema-only
    inventory in view and the chosen route is recorded per hypothesis.
  * HYP-27 — the three prompt intents route to the right first agent, and a user hypothesis
    passes the SAME gate + scoring as a generated one.

The intent classifier is exercised hard because it is the mode-3 front door. The orchestration
uses the stub backend + dry_run generator so it runs offline and deterministically.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_modes
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from . import intent as INT
from . import modes as M


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_modes_"))

    # ══ HYP-27 · intent classification ════════════════════════════════════════════════
    print("== HYP-27 · the three intents ==")
    def intent_of(p, inv=""):
        return INT.classify(p, inventory=inv).intent

    check("a yes/no claim about a gene -> HYPOTHESIS",
          intent_of("Is LDHC associated with survival here?") == INT.Intent.HYPOTHESIS)
    check("a declarative claim -> HYPOTHESIS",
          intent_of("LDHC drives progression in this cohort") == INT.Intent.HYPOTHESIS)
    check("an open 'what drives' question -> QUESTION",
          intent_of("What drives resistance in this cohort?") == INT.Intent.QUESTION)
    check("a 'why' question -> QUESTION",
          intent_of("Why do these tumours relapse?") == INT.Intent.QUESTION)
    check("an imperative -> TASK",
          intent_of("Run differential expression, tumour vs normal") == INT.Intent.TASK)
    check("a 'compute' imperative -> TASK",
          intent_of("Compute a tissue-restriction score per gene") == INT.Intent.TASK)
    check("'cluster the samples' -> TASK",
          intent_of("Cluster the samples and plot the result") == INT.Intent.TASK)

    print("\n== HYP-27 · the tricky boundary cases ==")
    # A yes/no OPENER about a named entity is a hypothesis even though it ends in '?'.
    check("'Is X associated with Y?' is a HYPOTHESIS, not a QUESTION (the '?' does not force it)",
          intent_of("Is BORIS associated with immune evasion?") == INT.Intent.HYPOTHESIS)
    # An imperative task verb at the very start wins over an incidental claim word.
    check("a leading task verb wins",
          intent_of("Plot the correlation between LDHC expression and survival")
          == INT.Intent.TASK)

    print("\n== HYP-27 · safe defaults, never QUESTION by accident ==")
    d = INT.classify("LDHC and survival")
    check("a bare claim-shaped fragment defaults to HYPOTHESIS", d.intent == INT.Intent.HYPOTHESIS)
    d2 = INT.classify("do the usual")
    check("a vague imperative defaults to TASK, never QUESTION (no unpaid generation)",
          d2.intent == INT.Intent.TASK)
    check("the decision records its reason and source",
          d.reason and d.source == "deterministic")

    print("\n== HYP-27 · LLM tiebreak sees schema only ==")
    seen = {}
    def _spy(p):
        seen["p"] = p
        return '{"intent":"question"}'
    # A genuinely ambiguous prompt with no keyword/claim signal reaches the LLM tiebreak.
    dec = INT.classify("the melanoma situation", inventory="cols: LDHC, survival_days",
                       llm_fn=_spy)
    check("an ambiguous prompt reaches the LLM tiebreak", dec.source == "llm")
    check("the tiebreak prompt carries the schema", "survival_days" in seen.get("p", ""))

    # ══ HYP-27 · hypothesis/task shapes route to the right agent ══════════════════════
    print("\n== HYP-27 · a user hypothesis passes the SAME gate + scoring ==")
    from . import generator as GEN
    h = M._prompt_hypothesis("LDHC is tissue-restricted and testis-specific in normal tissue")
    check("a user hypothesis has the score fields the selector needs",
          "falsifiability_score" in h and "overall_score" in h)
    kept, dropped = GEN.select([h], top_k=1, weights=GEN.SELECTION_WEIGHTS, gate=True)
    check("a well-formed user hypothesis is selected (not dropped)", len(kept) == 1)
    # No pre-selection keyword gate any more: every hypothesis, bench-only included, flows to the
    # LLM Requirements agent, which triages it (returning wet_lab_only when apt). So selection no
    # longer pre-drops a bench hypothesis — the general agent decides downstream.
    bench = M._prompt_hypothesis("CRISPR knockout of LDHC reduces melanoma sphere formation "
                                 "in a xenograft assay")
    bench["id"] = "bench_hyp"
    kept2, bench_dropped = GEN.select([h, bench], top_k=2, weights=GEN.SELECTION_WEIGHTS,
                                      gate=True)
    check("selection no longer pre-drops a bench hypothesis (LLM Requirements decides it)",
          not bench_dropped and any(k.hypothesis_id == "bench_hyp" for k in kept2))
    task = M._task_hypothesis("run differential expression")
    check("a TASK carries its imperative as an experiment_plan for the Executor",
          task.get("experiment_plan") == ["run differential expression"])

    # ══ user data reaches the Executor by reference (_DataProvider) ═══════════════════
    print("\n== user data is staged into the manifest by reference ==")
    from .provider import Provider
    from .resources import ResourceRequest
    data = tmp / "expr.tsv"
    data.write_text("gene\ts1\nHMX1\t0.8\n")
    inner = Provider(str(tmp / "ps"), offline=True, install_libs=False)
    wrapped = M._DataProvider(inner, [str(data)])
    man = wrapped.provision(ResourceRequest(hypothesis_id="h", statement="s",
                                            triage="needs_provisioning"))
    staged = man.staged_files()
    check("the user's file is a staged dataset in the manifest",
          any(Path(p).name == "expr.tsv" for p in staged))
    check("  …tagged as user-provided", any(i.tier == "user" for i in man.items))
    check("wrapper delegates other attributes to the inner Provider",
          wrapped.stage == inner.stage)

    # ══ HYP-25 + full-mode integration (stub backend, offline, dry_run generator) ═════
    print("\n== HYP-25/26 · mode 2 — step-1 anchor + generation (stub, offline) ==")
    paper = tmp / "paper.txt"
    paper.write_text("Here we show that LDHC is ectopically expressed in melanoma and drives "
                     "tumour progression, predicting poorer survival.")
    root = M.run_paper_data(
        paper=str(paper), data=[str(data)], out_dir=str(tmp / "out"),
        stage_dir=str(tmp / "out" / "stage"), backend="stub", model=None, top_k=2,
        stamp="260722_2000", offline=True, execute=False, model_profile="dry_run", quiet=True)
    check("mode 2 produces a run folder", root.exists())
    report = (root / "report.md").read_text() if (root / "report.md").exists() else ""
    check("mode 2 report was written", bool(report))
    check("the report has a Step-1 section (the paper's own claim)", "Step 1" in report)
    check("HYP-25 · step-1 gates NOTHING — hypotheses were still generated and reported",
          "## Hypotheses" in report and "H1." in report)
    check("the run is namespaced under paper+data", root.parent.name == "paper+data")
    # The central claim was extracted and recorded.
    import json
    chain = json.loads((root / "chain.json").read_text())
    check("the paper's central claim is recorded in the run",
          "LDHC" in str(chain.get("meta", {}).get("central_claim", "")))

    print("\n== HYP-27 · mode 3 — the prompt routes and a report is produced ==")
    root3 = M.run_data_prompt(
        data=[str(data)], prompt="Is HMX1 tissue-restricted in normal tissue?",
        out_dir=str(tmp / "out3"), stage_dir=str(tmp / "out3" / "stage"), backend="stub",
        model=None, top_k=1, stamp="260722_2001", offline=True, execute=False, quiet=True)
    check("mode 3 produces a run folder", root3.exists())
    chain3 = json.loads((root3 / "chain.json").read_text())
    check("the classified intent is recorded",
          chain3.get("meta", {}).get("intent", {}).get("intent") == "hypothesis")
    check("mode 3 report was written", (root3 / "report.md").exists())
    check("the run is namespaced under data+prompt", root3.parent.name == "data+prompt")

    print("\n== mode 3 · a TASK routes without inventing a hypothesis ==")
    root3t = M.run_data_prompt(
        data=[str(data)], prompt="Run differential expression on this matrix",
        out_dir=str(tmp / "out3t"), stage_dir=str(tmp / "out3t" / "stage"), backend="stub",
        model=None, top_k=1, stamp="260722_2002", offline=True, execute=False, quiet=True)
    chain3t = json.loads((root3t / "chain.json").read_text())
    check("a TASK prompt is classified as task", chain3t["meta"]["intent"]["intent"] == "task")
    check("  …and still produces the deliverable", (root3t / "report.md").exists())

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
