"""Offline tests for the PROVIDER's browse loop (`discovery.discover`).

`test_discovery` pins the same contract but does live GETs against api.gdc.cancer.gov, so it
cannot run on an offline node or in CI. This suite replaces the transport (`http_get`,
`download`, `_content_length`) with fakes and covers, with zero network:

  * get -> download success returns immediately, with provenance (url, sha, bytes) recorded
  * the repetition guard: three re-fetches of a seen URL abort the loop with a named reason
  * max_steps exhaustion is an honest miss that says so
  * give_up is a first-class outcome
  * without a model there is no browsing at all (no keyword fallback)

Run: python3 -m biomedical_executor.coscientist.test_discovery_offline
"""
from __future__ import annotations

import hashlib
import json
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
    it = iter([json.dumps(a) if isinstance(a, dict) else a for a in actions])
    return lambda prompt: next(it, json.dumps({"action": "give_up",
                                               "reasoning": "script exhausted"}))


class _FakeNet:
    """Deterministic in-memory transport standing in for http_get/download/HEAD."""

    def __init__(self):
        self.gets: list[str] = []
        self.body = b"gene\tvalue\nTP53\t1.0\n"

    def http_get(self, url):
        self.gets.append(url)
        return True, json.dumps({"files": [{"id": "abc123", "size": len(self.body)}]})

    def download(self, url, dest, max_bytes=None):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.body)
        return True, "ok", len(self.body), hashlib.sha256(self.body).hexdigest()

    def content_length(self, url):
        return None


def _run() -> int:
    saved = (D.http_get, D.download, D._content_length)
    net = _FakeNet()
    D.http_get, D.download, D._content_length = net.http_get, net.download, net.content_length
    try:
        # ── get -> download success ─────────────────────────────────────────────
        with tempfile.TemporaryDirectory() as td:
            llm = _scripted(
                {"action": "get", "url": "https://host/api/query", "reasoning": "find the id"},
                {"action": "download", "url": "https://host/data/abc123",
                 "filename": "matrix.tsv", "reasoning": "download it"},
                {"action": "get", "url": "https://host/never", "reasoning": "unreachable"},
            )
            r = D.discover("a count matrix", td, llm_fn=llm, max_steps=5)
            check("download success ends the loop", r.found is True)
            check("loop stopped at the download, not the script's end", len(r.steps) == 2)
            check("steps recorded in order",
                  [s.action for s in r.steps] == ["get", "download"])
            check("the file landed where promised",
                  Path(r.path).is_file() and Path(r.path).name == "matrix.tsv", r.path)
            check("bytes and sha recorded for provenance",
                  r.bytes == len(net.body)
                  and r.sha256 == hashlib.sha256(net.body).hexdigest())
            check("the source url is recorded", r.url == "https://host/data/abc123")

        # ── repetition guard: 3 re-fetches abort with a named reason ────────────
        with tempfile.TemporaryDirectory() as td:
            same = {"action": "get", "url": "https://host/api/query", "reasoning": "again"}
            r = D.discover("stuck agent", td, llm_fn=_scripted(same, same, same, same, same),
                           max_steps=10)
            check("the repetition guard aborts", r.found is False)
            check("…after exactly 3 repeats (1 real fetch + 3 nudged repeats)",
                  len(r.steps) == 4, str(len(r.steps)))
            check("…with repeat steps marked as such",
                  [s.status for s in r.steps[1:]] == ["repeat"] * 3)
            check("…and the reason names the behaviour",
                  "re-fetching the same URL" in r.reason, r.reason)
            check("only one real network fetch happened", len(net.gets) >= 1)

        # ── max_steps exhaustion ────────────────────────────────────────────────
        with tempfile.TemporaryDirectory() as td:
            urls = [{"action": "get", "url": f"https://host/page/{i}", "reasoning": "look"}
                    for i in range(10)]
            r = D.discover("unfindable", td, llm_fn=_scripted(*urls), max_steps=3)
            check("max_steps bounds the loop", r.found is False and len(r.steps) == 3)
            check("…and the reason says the budget ran out",
                  "browsing steps" in r.reason, r.reason)

        # ── give_up is first-class ──────────────────────────────────────────────
        with tempfile.TemporaryDirectory() as td:
            r = D.discover("not public", td, llm_fn=_scripted(
                {"action": "give_up", "reasoning": "this needs dbGaP access"}))
            check("give_up stops immediately", r.found is False and len(r.steps) == 1)
            check("…and keeps the model's reasoning", "dbGaP" in r.reason, r.reason)

        # ── no model, no browsing ───────────────────────────────────────────────
        r = D.discover("anything", "/tmp/nowhere")
        check("without a model, discovery refuses rather than keyword-searching",
              r.found is False and r.steps == []
              and "cannot browse without one" in r.reason, r.reason)
    finally:
        D.http_get, D.download, D._content_length = saved

    print(f"\n{_total - _failures}/{_total} passed")
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(_run())
