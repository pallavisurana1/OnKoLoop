"""Validation contract for the transport-level HTTP caching shim (http_cache.py).

The shim's correctness rests on a handful of properties; this test asserts each
one with a *fake* underlying ``Session.send`` (a call counter — no network), so
it is deterministic and offline:

  1.  disabled (no BIOEXEC_CACHE)  → pure passthrough, producer runs every time
  2.  miss then hit                → 2xx stored and re-served; underlying not re-hit
  3.  query-param order normalized → reordered params hit the same entry
  4.  never-cache hosts            → LLM/infra hosts are never cached
  5.  non-2xx not cached           → a 500 is retried, not memoized
  6.  streaming bypass             → stream=True passes straight through
  7.  T3 always-revalidates        → stored, but live mode still re-fetches
  8.  pinned mode miss             → raises OfflineCacheMiss
  9.  pinned mode hit              → serves stored entry, ignores TTL, no network
  10. POST body distinguishes keys → different bodies are different entries
  11. stale-on-failure             → network error falls back to a stored entry
  12. manifest                     → records hits/misses per host

Run:
    /opt/anaconda3/bin/python3 -m biomedical_executor.test_http_cache
"""
from __future__ import annotations

import os
import sys
import tempfile

import requests
from requests.structures import CaseInsensitiveDict

from . import http_cache as hc


def _resp(status=200, body=b'{"ok":1}', url="http://x/", ctype="application/json"):
    r = requests.Response()
    r.status_code = status
    r._content = body if isinstance(body, bytes) else body.encode()
    r._content_consumed = True
    r.headers = CaseInsensitiveDict({"Content-Type": ctype})
    r.url = url
    r.reason = "OK" if 200 <= status < 300 else "ERR"
    return r


class _Backend:
    """Plain-function fake for the underlying network send (unbound-safe)."""

    def __init__(self):
        self.calls = 0
        self.responder = lambda request: _resp(url=request.url)

    def send(self, session, request, **kwargs):   # matches Session.send(self, request)
        self.calls += 1
        return self.responder(request)


def _harness(mode="live", cache_path="unset"):
    """Install a fresh shim over a fake backend. Returns (backend, cache, teardown)."""
    backend = _Backend()
    real = requests.sessions.Session.send
    requests.sessions.Session.send = backend.send        # the "network"
    kw = {} if cache_path == "unset" else {"cache_path": cache_path}
    cache = hc.HTTPCache(mode=mode, **kw)
    cache.install()

    def teardown():
        cache.uninstall()
        requests.sessions.Session.send = real

    return backend, cache, teardown


def _run() -> int:
    failures = 0

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    os.environ.pop("BIOEXEC_HTTP_MODE", None)
    tmp = tempfile.mkdtemp()

    ENS = "https://rest.ensembl.org/lookup/id/ENSG1"       # T1
    DOI = "https://doi.org/10.1/x"                          # T3
    LLM = "https://openrouter.ai/api/v1/chat"              # never-cache

    # ── 1. disabled = passthrough ──────────────────────────────────────────
    os.environ.pop("BIOEXEC_CACHE", None)
    be, _, done = _harness(cache_path="unset")
    requests.get(ENS); requests.get(ENS)
    check("disabled: no caching (producer runs twice)", be.calls == 2)
    done()

    # ── 2. miss then hit ───────────────────────────────────────────────────
    cp = os.path.join(tmp, "c2.sqlite")
    be, cache, done = _harness(cache_path=cp)
    r1 = requests.get(ENS)
    r2 = requests.get(ENS)
    check("miss then hit: underlying hit once", be.calls == 1)
    check("hit: body re-served", r2.json() == {"ok": 1})
    check("hit: marked X-Bioexec-Cache", r2.headers.get("X-Bioexec-Cache") == "HIT")
    check("miss: first response not marked HIT", r1.headers.get("X-Bioexec-Cache") is None)
    done()

    # ── 3. query-param order normalized ────────────────────────────────────
    cp = os.path.join(tmp, "c3.sqlite")
    be, _, done = _harness(cache_path=cp)
    requests.get("https://rest.ensembl.org/x?a=1&b=2")
    requests.get("https://rest.ensembl.org/x?b=2&a=1")
    check("query order: reordered params hit same entry", be.calls == 1)
    done()

    # ── 4. never-cache hosts (LLM/infra) ───────────────────────────────────
    cp = os.path.join(tmp, "c4.sqlite")
    be, _, done = _harness(cache_path=cp)
    requests.get(LLM); requests.get(LLM)
    requests.get("http://localhost:11434/api"); requests.get("http://localhost:11434/api")
    check("never-cache: LLM + localhost always passthrough", be.calls == 4)
    done()

    # ── 5. non-2xx not cached ──────────────────────────────────────────────
    cp = os.path.join(tmp, "c5.sqlite")
    be, _, done = _harness(cache_path=cp)
    be.responder = lambda request: _resp(status=500, body=b"err", url=request.url)
    requests.get(ENS); requests.get(ENS)
    check("non-2xx: 500 not cached (retried)", be.calls == 2)
    done()

    # ── 6. streaming bypass ────────────────────────────────────────────────
    cp = os.path.join(tmp, "c6.sqlite")
    be, _, done = _harness(cache_path=cp)
    requests.get(ENS, stream=True); requests.get(ENS, stream=True)
    check("streaming: stream=True bypasses cache", be.calls == 2)
    done()

    # ── 7. T3 always-revalidates in live mode ──────────────────────────────
    cp = os.path.join(tmp, "c7.sqlite")
    be, _, done = _harness(cache_path=cp)
    requests.get(DOI); requests.get(DOI)
    check("T3: live mode re-fetches (ttl 0)", be.calls == 2)
    done()

    # ── 8/9. pinned mode: miss raises, hit serves (even T3, ignores TTL) ────
    cp = os.path.join(tmp, "c89.sqlite")
    be, _, done = _harness(cache_path=cp)         # live: stage two entries
    requests.get(ENS)
    requests.get(DOI)
    staged = be.calls
    done()
    be2, _, done = _harness(mode="pinned", cache_path=cp)
    raised = False
    try:
        requests.get("https://rest.uniprot.org/never-staged")
    except hc.OfflineCacheMiss:
        raised = True
    check("pinned: miss raises OfflineCacheMiss", raised)
    rp = requests.get(DOI)                          # T3, but pinned ignores TTL
    check("pinned: stored T3 entry served w/o network", be2.calls == 0)
    check("pinned: served body correct", rp.json() == {"ok": 1})
    done()
    check("staged two live entries", staged == 2)

    # ── 10. POST body distinguishes keys ───────────────────────────────────
    cp = os.path.join(tmp, "c10.sqlite")
    be, _, done = _harness(cache_path=cp)
    requests.post(ENS, data=b"AAA")
    requests.post(ENS, data=b"BBB")   # different body → miss
    requests.post(ENS, data=b"AAA")   # same as first → hit
    check("POST: distinct bodies distinct entries, same body hits", be.calls == 2)
    done()

    # ── 11. stale-on-failure ───────────────────────────────────────────────
    cp = os.path.join(tmp, "c11.sqlite")
    be, _, done = _harness(cache_path=cp)
    requests.get(ENS)                              # stage it (T1, stays fresh)
    done()
    # New harness whose backend always raises; T1 entry is fresh so it won't even
    # try the network — instead force staleness by using a T3 host with a prior
    # entry, so live mode attempts network, fails, and falls back to stale.
    cp2 = os.path.join(tmp, "c11b.sqlite")
    be, _, done = _harness(cache_path=cp2)
    requests.get(DOI)                              # stage T3 entry
    def _boom(request):
        raise requests.ConnectionError("network down")
    be.responder = _boom
    r = requests.get(DOI)                          # T3 stale → tries net → fails → stale
    check("stale-on-failure: serves stored entry when network fails", r.json() == {"ok": 1})
    done()

    # ── 12. manifest ───────────────────────────────────────────────────────
    cp = os.path.join(tmp, "c12.sqlite")
    be, cache, done = _harness(cache_path=cp)
    requests.get(ENS); requests.get(ENS)           # 1 miss + 1 hit
    man = cache.manifest()
    host = "rest.ensembl.org"
    check("manifest: host recorded with tier T1", man.get(host, {}).get("tier") == "T1")
    check("manifest: 1 miss + 1 hit", man[host]["misses"] == 1 and man[host]["hits"] == 1)
    done()

    print(f"\n{'ALL PASS' if failures == 0 else str(failures) + ' FAILURE(S)'}")
    return failures


if __name__ == "__main__":
    sys.exit(_run())
