"""Validation contract for the episodic store (Phase 2.1).

(The graduation gate / skill library — Phase 2.2 — is covered by
`biomedical_executor.tools.test_graduation`, which exercises the full staged -> promote ->
register_into path against a real ACMG candidate.)

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_memory
"""
from __future__ import annotations

import os
import sys
import tempfile

from .memory import EpisodicStore
from .bridge import Evidence


def _run() -> int:
    failures = 0

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = tempfile.mkdtemp()

    # ── Episodic store ──
    print("== episodic store (2.1) ==")
    store = EpisodicStore(os.path.join(tmp, "ep.sqlite"))
    ev1 = Evidence("h1", "Genomics Expert", "genomics", "LOF variants are pathogenic.", 0.8,
                   True, ["variant"], "gate ok", executor_task="t", status="uncertain",
                   metrics={"n_variants": 10})
    ev2 = Evidence("h2", "Cancer Biologist", "cancer", "CTAs drive evasion.", 0.7,
                   False, [], "no signal", status="not_testable")
    store.record(ev1, hypotheses_source="run1")
    store.record(ev2, hypotheses_source="run1")
    check("both episodes recorded", len(store.all_episodes()) == 2)
    check("episodes_for keys by hypothesis", len(store.episodes_for("h1")) == 1)
    check("metrics round-trip", store.episodes_for("h1")[0]["metrics"]["n_variants"] == 10)
    check("latest_status works", store.latest_status("h1") == "uncertain")
    # a refinement iteration links to the same hypothesis (Phase-3 substrate)
    ev1b = Evidence("h1", "Genomics Expert", "genomics", "LOF variants are pathogenic (refined).", 0.85,
                    True, ["variant"], "gate ok", status="supported")
    store.record(ev1b, hypotheses_source="run2", iteration=1, parent_hypothesis_id="h1")
    hist = store.episodes_for("h1")
    check("history accumulates across iterations", len(hist) == 2)
    check("latest reflects newest iteration", store.latest_status("h1") == "supported")
    check("status counts aggregate", store.counts_by_status().get("not_testable") == 1)

    total = 8
    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
