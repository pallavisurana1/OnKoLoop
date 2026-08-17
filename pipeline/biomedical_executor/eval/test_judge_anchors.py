"""Contract for the judge calibration anchors (validation layer 1).

The load-bearing assertion: the deterministic rule calls EVERY obvious case correctly. If it
failed one of these, the judge would be broken — inverting, ignoring the evidence, or
rubber-stamping — and no subtler verdict it produced could be trusted. This is the CI-safe
control (no backend); `judge_anchors.py --backend …` runs the same anchors against a live model.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.eval.test_judge_anchors
"""
from __future__ import annotations

import sys

from . import judge_anchors as JA


def _run() -> int:
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    print("== the deterministic rule calls every obvious case correctly ==")
    results = JA.run_anchors(llm_fn=None)
    for r in results:
        check(f"{r.anchor.name}: expected {r.anchor.expected}, got {r.got}", r.ok)

    print("\n== the suite covers all three verdicts + the key failure modes ==")
    expected = {a.expected for a in JA.ANCHORS}
    check("anchors span supported / refuted / uncertain",
          expected == {"supported", "refuted", "uncertain"})
    names = {a.name for a in JA.ANCHORS}
    check("includes a clear refutation (the '5>97' inversion guard)", "clear-refutation" in names)
    check("includes not-found (must NOT fabricate a verdict)", "not-found-uncertain" in names)
    check("includes source-disagreement (must abstain, not guess)",
          "source-disagreement-uncertain" in names)
    check("includes a non-restriction claim (must not read support into an unrelated metric)",
          "no-restriction-claim-uncertain" in names)

    print("\n== the anchors are genuinely obvious (every one carries its 'why') ==")
    check("every anchor states why its answer is unarguable",
          all(len(a.why) > 20 for a in JA.ANCHORS))

    print("\n== honest scope: these do NOT claim to validate the contestable middle ==")
    board = JA.render(results, who="deterministic rule")
    check("the scorecard states this is layer 1 (not the whole story)",
          "Layer 1 of 3" in board and "does NOT validate the contestable middle" in board)

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
