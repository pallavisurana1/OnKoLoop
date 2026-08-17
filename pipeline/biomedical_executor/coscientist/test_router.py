"""Contract for the intake router + Ask handler + depth routing (Phase 4.1).

Proves: hard structural signals win (hypotheses->Discover, file->Analyze); questions route to
Ask (and a plain query does NOT pay for the loop — the anti-collapse rule); multi-step Analyze
gets depth=full while a trivial one gets shallow; Ask stays sovereign (deterministic answer with
no backend, grounded on the real tool catalog).

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_router
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BIOEXEC_OFFLINE", "1")

from .router import route, classify_depth, Mode, Depth
from .ask import answer


def _run() -> int:
    failures = 0

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    # ── hard structural signals ──
    print("== structural signals ==")
    check("hypotheses.json -> DISCOVER",
          route("test these", has_hypotheses=True).mode == Mode.DISCOVER)
    check("data file (no discovery words) -> ANALYZE",
          route("classify each variant", has_data_file=True).mode == Mode.ANALYZE)
    check("data file + discovery words -> DISCOVER (intent beats file)",
          route("refine this hypothesis using the data", has_data_file=True).mode == Mode.DISCOVER)

    # ── keyword vote ──
    print("\n== keyword mode vote ==")
    check("'What is BRCA1?' -> ASK", route("What is BRCA1 and its disease associations?").mode == Mode.ASK)
    check("'Why are nonsense variants pathogenic?' -> ASK",
          route("Why are nonsense variants often pathogenic?").mode == Mode.ASK)
    check("'Classify the variants ...' -> ANALYZE",
          route("Classify the variants and report the pathogenic ones").mode == Mode.ANALYZE)
    check("'Generate hypotheses about ...' -> DISCOVER",
          route("Generate hypotheses about the cohort").mode == Mode.DISCOVER)
    check("'rank the hypotheses' -> DISCOVER", route("rank the hypotheses by score").mode == Mode.DISCOVER)

    # ── the anti-collapse rule: a bare question never pays for the loop ──
    print("\n== default is ASK (don't collapse the router into the loop) ==")
    check("no compute/discovery signal -> ASK (default)",
          route("BRCA1").mode == Mode.ASK)
    check("greeting/vague -> ASK", route("tell me something interesting").mode == Mode.ASK)

    # ── depth routing within Analyze ──
    print("\n== depth routing ==")
    check("single imperative -> shallow", classify_depth("classify the variants") == Depth.SHALLOW)
    check("'... and then ...' -> full", classify_depth("parse the file and then classify each variant") == Depth.FULL)
    check("'for each' -> full", classify_depth("for each variant compute the score") == Depth.FULL)
    check("long request (>40 words) -> full",
          classify_depth(" ".join(["word"] * 45)) == Depth.FULL)
    dshallow = route("classify the variants", has_data_file=True)
    check("shallow Analyze decision carries depth=shallow", dshallow.depth == Depth.SHALLOW)
    dfull = route("parse the file and then classify and report each variant", has_data_file=True)
    check("multi-step Analyze decision carries depth=full", dfull.depth == Depth.FULL)

    # ── Ask handler: sovereign deterministic answer, grounded on the real catalog ──
    print("\n== Ask handler (no backend -> deterministic, grounded) ==")
    a = answer("What can this system do?")
    check("deterministic answer when no llm_fn", a.source == "deterministic")
    check("grounded on real registered tools (acmg_pipeline present)", "acmg_pipeline" in a.grounded_on)
    check("answer text mentions a real capability", "acmg" in a.text.lower())
    check("know-how is surfaced", "know_how" in a.grounded_on)

    # llm path (stubbed) is used when provided
    a2 = answer("What is BRCA1?", llm_fn=lambda p, system=None: "BRCA1 is a tumor-suppressor gene.")
    check("llm_fn path used when provided", a2.source == "llm" and "tumor-suppressor" in a2.text)

    total = 22
    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
