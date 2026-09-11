"""Contract for the run folder and the timing tree (HYP-13, HYP-14).

Two things are being pinned. First, that a completed run folder is SELF-DESCRIBING: it says
what was asked, which model served each role, at what commit, and how to re-run it — because
a number without that provenance cannot be defended three months later.

Second, that the timing tree answers "why was this slow?", which a single total cannot.
The load-bearing assertions are the ones that make the number honest:
  * counters land on the INNERMOST active span, so a sub-agent's cost is not smeared over
    its parent;
  * a parent's wall-clock is never less than its children's (no double-counted totals);
  * queue/wait time is separated from compute — a busy cluster must not look like a slow
    pipeline.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_artifacts
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from .. import instrument
from .artifacts import RunDir, Span, Timing, fmt_duration, git_sha


def _explicit_hyp_wins() -> bool:
    t = Timing()
    with t.timed("executor", hyp=3):
        with t.timed("executor.coder", hyp=9):
            pass
    return next(s for s in t.spans if s.leaf == "coder").hyp == 9


def _run() -> int:  # noqa: C901
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = Path(tempfile.mkdtemp(prefix="bioexec_artifacts_"))

    # ══ HYP-14 · the timing tree ══════════════════════════════════════════════════════
    print("== HYP-14 · nesting ==")
    t = Timing()
    with t.timed("executor", hyp=1):
        with t.timed("executor.coder", hyp=1):
            pass
        with t.timed("executor.verifier", hyp=1):
            pass
    with t.timed("summarizer"):
        pass

    check("every span is recorded", len(t.spans) == 4)
    roots = {s.name for s in t.roots()}
    check("roots are the top-level stages only", roots == {"executor", "summarizer"})
    check("sub-agents are NOT roots (their time is inside their parent)",
          "executor.coder" not in roots)
    ex = next(s for s in t.spans if s.name == "executor")
    check("children resolve from the dotted name",
          {c.leaf for c in t.children_of(ex)} == {"coder", "verifier"})
    check("depth is derived from the dots", ex.depth == 0
          and next(s for s in t.spans if s.leaf == "coder").depth == 1)
    check("hypothesis tag is carried on the span", ex.hyp == 1)

    # A child of a DIFFERENT hypothesis must not attach to this parent — otherwise h2's
    # coder time shows up under h1 and the per-hypothesis breakdown is fiction.
    t2 = Timing()
    with t2.timed("executor", hyp=1):
        pass
    with t2.timed("executor.coder", hyp=2):
        pass
    check("a child of another hypothesis does not attach to this parent",
          t2.children_of(next(s for s in t2.spans if s.hyp == 1)) == [])

    print("\n== HYP-14 · counters attach to the ACTIVE (innermost) span ==")
    t = Timing()
    with t.timed("executor", hyp=1) as outer:
        instrument.record_llm_call(model="m", prompt_tokens=10, completion_tokens=5)
        with t.timed("executor.coder", hyp=1) as inner:
            instrument.record_llm_call(model="m", prompt_tokens=100, completion_tokens=50,
                                       attempts=3)
        instrument.record_llm_call(model="m", prompt_tokens=1, completion_tokens=1)
    check("inner span gets the calls made inside it", inner.llm_calls == 1)
    check("  …with its own tokens", inner.tokens == 150)
    check("  …and its retry count", inner.attempts == 3)
    check("outer span keeps only its OWN calls (not smeared from the child)",
          outer.llm_calls == 2 and outer.tokens == 17)
    check("the active span is restored when the inner one exits", t.active is None)
    check("run totals sum across the whole tree", t.totals()["llm_tokens"] == 167)
    check("retries surface in the note column", "2 retries" in inner.note_text())

    print("\n== HYP-14 · a child inherits its parent's hypothesis ==")
    # Inner components (coder, sandbox) do not know which hypothesis is running — that is the
    # orchestrator's concern. Without inheritance their spans carry hyp=None, fail to match
    # the parent, and vanish from the rendered tree while still counting toward totals.
    t = Timing()
    with t.timed("executor", hyp=3):
        with t.timed("executor.coder"):
            pass
    kid = next(s for s in t.spans if s.leaf == "coder")
    check("an unspecified hyp is inherited from the enclosing span", kid.hyp == 3)
    check("  …so the child renders under its parent",
          t.children_of(next(s for s in t.spans if s.name == "executor")) == [kid])
    check("  …and an explicit hyp still wins over inheritance",
          _explicit_hyp_wins())

    print("\n== HYP-14 · attribution survives a task that captured a stale context ==")
    # An Academy agent's asyncio task captures its context AT LAUNCH, before the coder's span
    # exists. Asking the installed timer for the span open RIGHT NOW is what puts the call on
    # the coder instead of rolling it up to the parent.
    t = Timing()
    ttok = instrument.set_timing(t)
    with t.timed("executor", hyp=1):
        stale = instrument.set_active(next(s for s in t.spans if s.name == "executor"))
        with t.timed("executor.coder", hyp=1):
            instrument.record_llm_call(model="m", prompt_tokens=10, completion_tokens=1)
        instrument.reset_active(stale)
    instrument.reset_timing(ttok)
    coder = next(s for s in t.spans if s.leaf == "coder")
    parent = next(s for s in t.spans if s.name == "executor")
    check("the call lands on the sub-agent that made it", coder.llm_calls == 1)
    check("  …and NOT on the parent it was launched under", parent.llm_calls == 0)

    print("\n== HYP-14 · totals, and queue excluded from compute ==")
    t = Timing()
    with t.timed("executor", hyp=1):
        with t.timed("executor.coder", hyp=1):
            time.sleep(0.02)
        with t.timed("executor.galaxy_queue", hyp=1, queue=True):
            time.sleep(0.05)
    kids = t.children_of(next(s for s in t.spans if s.name == "executor"))
    check("parent wall-clock >= sum of its children (never double-counted)",
          next(s for s in t.spans if s.name == "executor").elapsed
          >= sum(k.elapsed for k in kids) - 1e-6)
    check("total equals the sum of ROOT spans only",
          abs(t.total_seconds() - next(s for s in t.spans if s.name == "executor").elapsed) < 1e-6)
    check("queue time is measured", t.queue_seconds() >= 0.05)
    check("compute = total - queue", abs(t.compute_seconds()
                                         - (t.total_seconds() - t.queue_seconds())) < 1e-9)
    check("compute is strictly less than total when there was a wait",
          t.compute_seconds() < t.total_seconds())
    check("a queue span says so in its notes",
          "WAITING" in next(s for s in t.spans if s.queue).note_text())

    print("\n== HYP-14 · a span that raises is still recorded ==")
    t = Timing()
    try:
        with t.timed("executor", hyp=1):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    check("the failed stage still produced a row", len(t.spans) == 1)
    check("  …and it is closed (has an end time)", t.spans[0].ended is not None)
    check("  …and the active span was reset despite the exception",
          t.active is None and instrument.active() is None)

    print("\n== HYP-14 · rendering ==")
    check("durations render human-readably",
          fmt_duration(0.4) == "0.4s" and fmt_duration(48) == "48s"
          and fmt_duration(391) == "6m 31s" and fmt_duration(3661) == "1h 01m 01s")
    t = Timing()
    with t.timed("executor", hyp=1):
        instrument.record_llm_call(model="qwen", prompt_tokens=1000, completion_tokens=200)
        with t.timed("executor.coder", hyp=1):
            instrument.record_llm_call(model="qwen", prompt_tokens=50, completion_tokens=10)
        with t.timed("executor.galaxy_queue", hyp=1, queue=True):
            pass
    txt = t.render({"run": "260722_1432", "executor": "qwen2.5-32b-vllm"})
    check("header line carries the run and the model", "qwen2.5-32b-vllm" in txt)
    check("column headers present", "stage / sub-agent" in txt and "llm_tokens" in txt)
    check("parent row rendered", "executor" in txt)
    check("sub-agent rows are indented under their parent", "├─" in txt or "└─" in txt)
    check("TOTAL row present", "TOTAL" in txt)
    check("queue is broken out and labelled", "of which queue/wait" in txt)
    check("tokens are thousands-separated", "1,200" in txt or "1,260" in txt)
    check("render is plain text, not JSON", not txt.lstrip().startswith("{"))

    # Deeper than two levels still records, but does not clutter the rendered tree.
    t = Timing()
    with t.timed("executor", hyp=1):
        with t.timed("executor.coder", hyp=1):
            with t.timed("executor.coder.attempt1", hyp=1):
                pass
    check("depth-2 spans are still recorded", len(t.spans) == 3)
    check("…but rendering stops at two levels (readability over completeness)",
          "attempt1" not in t.render())

    # ══ HYP-13 · the run folder ═══════════════════════════════════════════════════════
    print("\n== HYP-13 · run folder layout ==")
    run = RunDir(tmp / "outputs" / "paper+data", stamp="260722_1432")
    check("run root is stamped", run.root.name == "run_260722_1432")
    check("input/ slot exists in the layout", run.input_dir.name == "input")
    check("config.log lives under input/", run.config_log.parent == run.input_dir)
    check("timing.log at the run root", run.timing_log.name == "timing.log")
    check("report.md at the run root", run.report_md.name == "report.md")
    check("run.log is the master trace", run.run_log.name == "run.log")
    check("analysis/ is per hypothesis", run.analysis_dir(2).parts[-2:] == ("analysis", "h2"))
    check("figures/ and tables/ slots exist",
          run.figures_dir.name == "figures" and run.tables_dir.name == "tables")
    check("the pre-existing per-agent slots are untouched",
          run.path("req", 1, "json").parts[-2:] == ("req", "h1.json"))

    print("\n== HYP-13 · inputs are copied in, not referenced ==")
    src = tmp / "skcm_expression.tsv"
    src.write_text("gene\ts1\ts2\nLDHC\t1\t2\n")
    saved = run.save_input(src)
    check("a user file is copied into input/", saved.exists() and saved.parent == run.input_dir)
    check("  …with its content intact", "LDHC" in saved.read_text())
    prompt_file = run.save_input_text("prompt.txt", "focus on melanoma")
    check("a non-file input (the prompt) is persisted too",
          prompt_file.read_text() == "focus on melanoma")
    src.unlink()
    check("the run folder survives deletion of the original input", saved.exists())

    bundle = tmp / "validation_tables"
    bundle.mkdir()
    (bundle / "loci.tsv").write_text("rsid\npaper_lead\n")
    saved_bundle = run.save_input(bundle)
    bundle.rename(tmp / "validation_tables_moved")
    check("a user data directory is copied recursively into input/",
          (saved_bundle / "loci.tsv").exists())

    print("\n== HYP-13 · config.log pins models, sha, seeds, flags ==")
    run.write_config(
        mode="paper+data",
        models={"executor": "qwen2.5-32b-vllm (vllm/Qwen2.5-32B-Instruct)",
                "requirements": "claude-openrouter (openrouter/anthropic/claude-opus-4-8)"},
        flags={"top_k": 5, "paper": "PMC552320.pdf"},
        seeds={"python": 0},
        command="bioexec --mode paper+data --paper PMC552320.pdf --data skcm.tsv",
    )
    cfg = run.config_log.read_text()
    check("config.log written", run.config_log.exists())
    check("mode recorded", "paper+data" in cfg)
    check("the RESOLVED model tag is pinned, not just the role",
          "qwen2.5-32b-vllm (vllm/Qwen2.5-32B-Instruct)" in cfg)
    check("each role is named", "executor" in cfg and "requirements" in cfg)
    check("git sha recorded", "git sha" in cfg)
    check("seeds recorded", "SEEDS" in cfg and "python" in cfg)
    check("flags recorded", "top_k" in cfg)
    check("the re-run command is in the folder", "bioexec --mode paper+data" in cfg)
    check("config.log is plain text, not JSON", not cfg.lstrip().startswith("{"))
    check("git_sha never raises, even outside a repo", isinstance(git_sha(), str))

    print("\n== HYP-13 · stages write to the right slots and chain.json indexes them ==")
    run.register(1, "hyp-uuid-1", "LDHC is associated with survival", overall_score=0.82)
    tr = run.trace("req", 1)
    tr("testable claim: LDHC-high vs LDHC-low overall survival")
    tr.flush()
    run.record(1, "req", run.path("req", 1))
    run.write_json("req", 1, {"data_sufficiency": "provided_data_sufficient"})
    adir = run.analysis_dir(1)
    adir.mkdir(parents=True, exist_ok=True)
    (adir / "survival.tsv").write_text("group\tmedian\nhigh\t18\nlow\t31\n")
    check("agent log landed in its slot", run.path("req", 1).exists())
    check("agent json landed beside it", run.path("req", 1, "json").exists())
    check("analysis artifacts land under analysis/hN", (adir / "survival.tsv").exists())

    with run.timed("requirements", hyp=1):
        instrument.record_llm_call(model="qwen", prompt_tokens=12700, completion_tokens=300)
    run.set_status(1, "validated")
    run.write_timing({"run": run.stamp, "mode": "paper+data"})
    chain = json.loads(run.write_chain({"mode": "paper+data"}).read_text())

    check("timing.log written from the run", run.timing_log.exists())
    check("  …and it has a real row in it", "requirements" in run.timing_log.read_text())
    check("chain.json carries a MACHINE copy of timing (the sweep never parses text)",
          chain["timing"]["llm_tokens"] == 13000)
    check("  …including per-span detail",
          any(s["name"] == "requirements" for s in chain["timing"]["spans"]))
    check("chain.json indexes the hypothesis", chain["hypotheses"][0]["hypothesis_id"] == "hyp-uuid-1")
    check("  …its status", chain["hypotheses"][0]["status"] == "validated")
    check("  …and run-relative artifact paths", chain["hypotheses"][0]["paths"]["req"] == "req/h1.log")
    check("meta is preserved", chain["meta"]["mode"] == "paper+data")

    print("\n== HYP-13 · merge_chain preserves an orchestrator's index ==")
    # The entrypoint and the orchestrator both hold a RunDir for the same folder. A second
    # RunDir with NO registered entries must not overwrite the first's hypotheses + meta.
    other = RunDir(tmp / "outputs" / "paper+data", stamp="260722_1432")
    with other.timed("pipeline"):
        instrument.record_llm_call(model="m", prompt_tokens=5, completion_tokens=5)
    merged = json.loads(other.merge_chain({"mode": "paper+data", "command": "bioexec ..."}).read_text())
    check("the orchestrator's hypotheses survive a merge from an empty RunDir",
          merged["hypotheses"][0]["hypothesis_id"] == "hyp-uuid-1")
    check("  …and its existing meta is preserved", merged["meta"]["mode"] == "paper+data")
    check("the entrypoint's new meta keys are added", merged["meta"]["command"] == "bioexec ...")
    check("the entrypoint's timing replaces the orchestrator's",
          any(s["name"] == "pipeline" for s in merged["timing"]["spans"]))

    print("\n== HYP-13 · resumability: a stage re-runs from the folder alone ==")
    handoff = json.loads(run.path("req", 1, "json").read_text())
    check("the next agent's input is readable from disk with no live objects",
          handoff["data_sufficiency"] == "provided_data_sufficient")
    check("the run folder names its own inputs so a re-run needs nothing external",
          (run.input_dir / "skcm_expression.tsv").exists())

    # Backward compatibility — the existing pipeline builds RunDir the same way it always did.
    print("\n== backward compatibility ==")
    old = RunDir(tmp / "outputs" / "demo")
    check("stamp defaults to now", len(old.stamp) == 11 and "_" in old.stamp)
    check("master_log path unchanged", old.master_log.name == f"run_{old.stamp}.log")
    check("summary_log path unchanged", old.summary_log.name == "summary.log")
    check("a fresh RunDir starts with an empty timing tree", old.timing.spans == [])
    check("Span is exported for callers that build one directly",
          Span(name="x").tokens == 0)

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
