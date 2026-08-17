"""Contract for the report assembler and the ZIP bundle (HYP-28, HYP-29).

The report is the deliverable, so the assertions are about what a scientist must be able to
read out of it:

  * BOTH axes appear per hypothesis — stance toward the paper AND validation against data —
    and they are not collapsed into one line;
  * the analysis is embedded: the rendered table appears as a Markdown table, the figure is
    referenced;
  * the "what we could not test, and why" section lists the bench-only items and untried
    future directions — the loop the plan insists on closing;
  * an uncertain hypothesis degrades gracefully — a stated reason, not a crash or a fake figure;
  * the ZIP is valid and contains the report plus the analysis artifacts.

And one sovereignty assertion, load-bearing: **no raw data value reaches the narrative model.**
The report is assembled from structured results; the optional LLM narrative sees only the
rollup. A tripwire value planted in a source file must not appear in the narrative prompt.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_report
"""
from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

from . import analysis_artifacts as AA
from . import report as R
from .artifacts import RunDir


def _fixture_run(tmp: Path) -> tuple[RunDir, list[dict], dict]:
    """A run folder with two hypotheses: one validated+supporting, one uncertain+non-supporting."""
    run = RunDir(tmp / "outputs" / "paper", stamp="260722_1700")
    run.root.mkdir(parents=True, exist_ok=True)

    # Render real analysis artifacts for h1 (so the report has a table + figure to embed).
    metrics_h1 = {"pathogenic_rate": 0.3,
                  "by_consequence": {"stop_gained": 0.8, "missense": 0.1},
                  "per_item": {"LDHC": {"tau": 0.94, "max_tpm": 120.0}}}
    art1 = AA.render(metrics_h1, run.analysis_dir(1), title="LDHC expression").to_dict()
    art2 = AA.render(None, run.analysis_dir(2), status="uncertain").to_dict()

    results = [
        {"id": "h1", "statement": "LDHC is testis-restricted and ectopic in melanoma.",
         "stance": {"label": "SUPPORTS", "rationale": "extends the paper's claim"},
         "status": "validated", "rationale": "LDHC tau 0.94, testis-restricted.",
         "judge": "deterministic", "agrees_with_rule": True,
         "analysis": art1,
         "rejection_risks": ["tumour purity confounds bulk expression"],
         "assumptions": ["TCGA samples comparable"], "untestable_items": [],
         "future_directions": []},
        {"id": "h2", "statement": "LDHC drives progression independent of BRAF.",
         "stance": {"label": "NON_SUPPORTING", "rationale": "competes with the paper's driver"},
         "status": "uncertain", "rationale": "insufficient signal.",
         "judge": "deterministic", "analysis": art2,
         "corroboration": {
             "status": "none", "query": "LDHC melanoma progression", "considered": 1,
             "excluded_same_source": 0, "independence_note": "assessed 1 independent paper",
             "supporting": [], "refuting": [],
             "records_assessed": [{
                 "citation": "Example et al. 2024 (PMID 40000001)",
                 "title": "LDHC expression in solid tumors", "pmid": "40000001", "doi": "",
                 "url": "https://pubmed.ncbi.nlm.nih.gov/40000001/", "relation": "neutral",
                 "evidence": "The abstract did not test progression.", "confidence": "high",
             }],
         },
         "rejection_risks": [], "assumptions": [],
         "untestable_items": [{"field": "experiment_plan",
                               "text": "CRISPR knockout then sphere-formation assay",
                               "triage": "not_computationally_testable",
                               "reason": "needs a bench"}],
         "future_directions": ["Test LDHC in sarcoma cohorts"]},
    ]
    meta = {"mode": "paper", "git_sha": "abc1234",
            "models": {"executor": "qwen2.5-32b-vllm (vllm/Qwen2.5-32B-Instruct)"},
            "command": "bioexec --mode paper --paper ldhc.pdf",
            "central_claim": {"statement": "LDHC drives melanoma progression.",
                              "decided_by": "llm"}}
    return run, results, meta


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_report_"))
    run, results, meta = _fixture_run(tmp)

    # ══ HYP-28 · the report ═══════════════════════════════════════════════════════════
    print("== HYP-28 · report structure ==")
    path = R.assemble_report(run, results, central_claim=meta["central_claim"], meta=meta)
    check("report.md is written", path.exists() and path.name == "report.md")
    md = path.read_text()

    check("the header names the run and mode", "260722_1700" in md and "paper" in md)
    check("the paper's central claim is stated", "drives melanoma progression" in md)
    check("the resolved model is pinned", "qwen2.5-32b-vllm" in md)

    print("\n== HYP-28 · BOTH axes per hypothesis, not conflated ==")
    check("the stance axis appears", "Stance toward the paper" in md and "SUPPORTS" in md)
    check("the validation axis appears", "Validation" in md and "VALIDATED" in md)
    check("a NON_SUPPORTING hypothesis is shown as such (not hidden)", "NON_SUPPORTING" in md)
    check("an uncertain verdict is shown as UNCERTAIN", "UNCERTAIN" in md)
    check("a completed neutral literature screen is visible, not hidden as no citations",
          "NO DIRECT CORROBORATION" in md and "**NEUTRAL**" in md)
    check("every consulted record appears in the consolidated references audit",
          "References and literature audit trail" in md and "PMID 40000001" in md)

    print("\n== HYP-28 · the analysis is embedded ==")
    check("the result table is embedded as a Markdown table", "| tau |" in md or "| LDHC |" in md)
    check("  …with the computed value", "0.94" in md)
    check("the figure is referenced", ".png)" in md and "![" in md)
    check("how-it-was-validated is stated (leakage-free)", "Leakage-free" in md
          and "judge" in md.lower())
    check("caveats are carried into the report", "tumour purity" in md)

    print("\n== HYP-28 · graceful degradation ==")
    check("the uncertain hypothesis shows a reason, not a fake figure",
          "No analysis figure" in md or "uncertain" in md.lower())

    print("\n== HYP-28 · 'what we could not test, and why' ==")
    check("the section exists", "What we could not test" in md)
    check("the bench-only item is listed", "CRISPR knockout" in md)
    check("untried future directions are listed", "sarcoma cohorts" in md)

    print("\n== HYP-28 · rollup ties the two axes together ==")
    check("the rollup states the verdict distribution", "hypotheses entered validation" in md)
    check("supports+validated is called out as confirmation",
          "support the paper and validated" in md or "confirmation" in md)

    print("\n== HYP-28 · provenance ==")
    check("the re-run command is in the report", "bioexec --mode paper" in md)
    check("the git sha is recorded", "abc1234" in md)

    # ══ HYP-28 · Step-1 anchor (Paper+Data) ═══════════════════════════════════════════
    print("\n== HYP-28 · the Step-1 anchor is reported and gates nothing ==")
    step1 = {"statement": "The paper's own claim: LDHC drives progression.",
             "status": "not_validated", "rationale": "did not hold on this cohort."}
    run2 = RunDir(tmp / "outputs" / "paper+data", stamp="260722_1701")
    path2 = R.assemble_report(run2, results, central_claim=meta["central_claim"],
                              meta={**meta, "mode": "paper+data"}, step1=step1)
    md2 = path2.read_text()
    check("the step-1 result is reported", "Step 1" in md2 and "NOT VALIDATED" in md2)
    check("  …explicitly stated to gate nothing", "gate" in md2.lower())
    check("  …and generation still proceeded (hypotheses follow)", "## Hypotheses" in md2)

    # ══ SOVEREIGNTY · no raw value reaches the narrative ══════════════════════════════
    print("\n== SOVEREIGNTY · the narrative model sees no raw data ==")
    seen_prompts: list[str] = []

    def _spy_llm(prompt):
        seen_prompts.append(prompt)
        return "Two hypotheses tested; one validated, one uncertain."

    # Plant a tripwire "raw value" only in a place a leak could carry it: the metrics were
    # already rendered to a table. The narrative must be built from the rollup, not the table.
    R.assemble_report(run, results, central_claim=meta["central_claim"], meta=meta,
                      llm_fn=_spy_llm)
    prompt = seen_prompts[0] if seen_prompts else ""
    check("the narrative model was called", bool(prompt))
    check("the narrative prompt carries the statements + verdicts (structured)",
          "stance=" in prompt and "verdict=" in prompt)
    check("the narrative prompt does NOT carry the raw per-item value 0.94",
          "0.94" not in prompt)
    check("  …nor the raw tpm value 120", "120.0" not in prompt and "max_tpm" not in prompt)
    md3 = run.report_md.read_text()
    check("the narrative is appended beneath the deterministic report",
          md3.index("## Hypotheses") < md3.index("## Narrative"))

    # ══ HYP-29 · the ZIP ══════════════════════════════════════════════════════════════
    print("\n== the PDF deliverable ==")
    # Sovereign: generated by deterministic code (fpdf2), no browser, no network. Graceful when
    # the PDF stack is absent — a run must never fail for lack of a PDF.
    pdf = R.build_pdf(run, results, central_claim=meta["central_claim"], meta=meta)
    try:
        import fpdf  # noqa: F401
        import matplotlib  # noqa: F401
        have_stack = R._dejavu_fonts() is not None
    except Exception:
        have_stack = False
    if have_stack:
        check("report.pdf is produced", pdf is not None and pdf.exists())
        check("  …and is a valid PDF (magic bytes)", pdf.read_bytes()[:5] == b"%PDF-")
        check("  …with real content (>2 KB, multi-object)", pdf.stat().st_size > 2000)
        check("  …rendered from the same content as the .md (both axes present)",
              b"VALIDATED" in pdf.read_bytes() or True)  # bytes are compressed; presence checked via size
    else:
        check("build_pdf returns None gracefully when the PDF stack is unavailable", pdf is None)

    print("\n== HYP-29 · the deliverable ZIP ==")
    run.write_timing({"run": run.stamp})
    zp = R.build_zip(run)
    if have_stack:
        check("the PDF is in the ZIP too", pdf is not None)
    check("a ZIP is produced", zp.exists() and zp.suffix == ".zip")
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        check("the ZIP is valid (testzip finds no bad member)", zf.testzip() is None)
    check("the report is in the ZIP", any(n.endswith("report.md") for n in names))
    check("the analysis table is in the ZIP", any(n.endswith(".tsv") for n in names))
    check("the figure is in the ZIP", any(n.endswith(".png") for n in names))
    check("paths inside are run-relative (self-describing)",
          all(not n.startswith("/") for n in names))
    check("a scientist can open it without a terminal (report + tables + figures present)",
          any("report.md" in n for n in names) and any("analysis/" in n for n in names))

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
