"""Tests for the PROVIDER's browsing agent.

The behaviour under test is deliberately NOT "does it find the right dataset" — that depends
on a model and on what is public today, so it belongs in a live run, not a unit test. What is
pinned here is everything that must hold regardless of which model is driving:

  * the loop executes the actions it is given, in order, and stops when it has a file
  * a size ceiling is enforced MID-STREAM, not from a Content-Length header a server may lie
    about or omit
  * every URL and decision is recorded, because provenance is the whole audit trail
  * with no model there is NO keyword fallback — that fallback was the ceiling this replaced,
    and quietly restoring it would undo the change
  * giving up is a first-class outcome, not an error

The model is scripted here so the loop is testable offline and for free.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from . import discovery as D

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


def _scripted(*actions):
    """A fake model that emits a fixed sequence of actions."""
    it = iter([json.dumps(a) if isinstance(a, dict) else a for a in actions])
    return lambda prompt: next(it, json.dumps({"action": "give_up",
                                               "reasoning": "script exhausted"}))


def _run() -> int:
    # ── no model: an honest miss, NOT a keyword fallback ───────────────────────
    r = D.discover("anything", "/tmp/nowhere")
    check("without a model, discovery does not run", r.found is False)
    check("…and says why, naming it as a reasoning task",
          "cannot browse without one" in r.reason, r.reason)
    check("…and attempts nothing", r.steps == [])

    # ── the loop executes actions and stops on a successful download ───────────
    with tempfile.TemporaryDirectory() as td:
        llm = _scripted(
            {"action": "get", "url": "https://api.gdc.cancer.gov/status",
             "reasoning": "check the API is reachable"},
            {"action": "download", "url": "https://api.gdc.cancer.gov/status",
             "filename": "status.json", "reasoning": "small known-good file"},
            {"action": "get", "url": "https://example.com/never",
             "reasoning": "should not be reached"},
        )
        r = D.discover("a tiny file", td, llm_fn=llm, max_steps=5)
        check("a successful download ends the loop", r.found is True, r.reason)
        check("the third action is never executed", len(r.steps) == 2,
              str([s.action for s in r.steps]))
        check("bytes are recorded", r.bytes > 0)
        check("a sha256 is recorded", len(r.sha256) == 64, r.sha256)
        check("the file actually lands on disk", Path(r.path).exists(), r.path)
        check("provenance lists every URL visited, in order",
              len(r.urls_visited) == 2 and all(u.startswith("https://") for u in r.urls_visited),
              str(r.urls_visited))
        check("each step keeps the reasoning that chose it",
              all(s.reasoning for s in r.steps), str([s.reasoning for s in r.steps]))

    # ── the size ceiling is enforced mid-stream ────────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        llm = _scripted({"action": "download",
                         "url": "https://api.gdc.cancer.gov/status",
                         "filename": "big.json", "reasoning": "test the ceiling"})
        r = D.discover("something large", td, llm_fn=llm, max_bytes=10)
        check("a download over the ceiling is refused", r.found is False)
        # Check the DOWNLOAD step, not the last one — the loop continues after a failure, so
        # steps[-1] is whatever came next (here, the scripted give_up).
        dl = [s for s in r.steps if s.action == "download"]
        check("…and the refusal names the ceiling",
              dl and "ceiling" in dl[0].detail,
              dl[0].detail if dl else "no download step")
        check("…and no partial file is left behind",
              not any(p.name == "big.json" for p in Path(td).iterdir()),
              str(list(Path(td).iterdir())))

    # ── give_up is a first-class outcome ───────────────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        llm = _scripted({"action": "give_up",
                         "reasoning": "this describes bench work; no repository holds it"})
        r = D.discover("CRISPR-Cas9 knockout constructs", td, llm_fn=llm)
        check("give_up ends the loop without an error", r.found is False)
        check("…and the stated reason is preserved verbatim",
              "bench work" in r.reason, r.reason)
        check("…and it is recorded as a step", r.steps and r.steps[0].action == "give_up")

    # ── step ceiling ───────────────────────────────────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        llm = lambda p: json.dumps({"action": "get", "url": "https://api.gdc.cancer.gov/status",
                                    "reasoning": "loop forever"})
        r = D.discover("unfindable", td, llm_fn=llm, max_steps=3)
        check("the step ceiling stops an endless loop", len(r.steps) == 3,
              str(len(r.steps)))
        check("…and says so", "browsing steps" in r.reason, r.reason)

    # ── malformed model output must not crash the loop ─────────────────────────
    with tempfile.TemporaryDirectory() as td:
        r = D.discover("x", td, llm_fn=_scripted("not json at all", "still not json"),
                       max_steps=2)
        check("unparseable model output is handled, not raised", r.found is False)
        check("…and is recorded rather than silently skipped", len(r.steps) >= 1)

    # ── a failed download is recorded and the loop continues ───────────────────
    with tempfile.TemporaryDirectory() as td:
        llm = _scripted(
            {"action": "download", "url": "https://api.gdc.cancer.gov/definitely-not-here",
             "filename": "a.bin", "reasoning": "will 404"},
            {"action": "download", "url": "https://api.gdc.cancer.gov/status",
             "filename": "b.json", "reasoning": "fallback that works"},
        )
        r = D.discover("resilience", td, llm_fn=llm, max_steps=4)
        check("a failed download does not end the run", r.found is True, r.reason)
        check("…and the failure is still in the trace",
              any(s.status == "error" for s in r.steps),
              str([(s.action, s.status) for s in r.steps]))

    # ── filenames from a model are sanitised ───────────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        llm = _scripted({"action": "download", "url": "https://api.gdc.cancer.gov/status",
                         "filename": "../../etc/passwd", "reasoning": "path traversal"})
        r = D.discover("hostile filename", td, llm_fn=llm)
        check("a traversal filename cannot escape the destination directory",
              (not r.found) or Path(r.path).parent == Path(td), r.path)

    print(f"\n{_total - _failures}/{_total} passed"
          + ("" if not _failures else f"  — {_failures} FAILURE(S)"))
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(_run())
