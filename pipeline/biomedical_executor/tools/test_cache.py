"""Validation contract for the Phase 0.4 annotation cache.

The cache memoizes the live annotation APIs so repeated lookups don't re-hit the network
(fixes NCBI/gnomAD/VEP rate-limit noise; makes the harness reproducible). Its correctness
rests on four properties — this test asserts all four with an in-memory producer (no network):

  1. a genuine result is stored and re-served (a HIT does not re-run the producer)
  2. a genuine `None` (absent from source) IS cached (so "not found" isn't re-queried)
  3. a transient failure (producer raises) returns None but is NOT cached (retried next call)
  4. with no BIOEXEC_CACHE set, the cache is a no-op (producer runs every time)

Run:
    /opt/anaconda3/bin/python3 -m biomedical_executor.tools.test_cache
"""
from __future__ import annotations

import os
import sys
import tempfile

from . import biomedical_tools as bt


def _run() -> int:
    failures = 0
    tmp = tempfile.mkdtemp()
    cache_path = os.path.join(tmp, "cache.sqlite")

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    # ── 4. disabled = no-op (producer runs every time) ──
    os.environ.pop("BIOEXEC_CACHE", None)
    calls = {"n": 0}
    def prod_ok():
        calls["n"] += 1
        return {"v": 42}
    bt._cached_call("t", "k", prod_ok)
    bt._cached_call("t", "k", prod_ok)
    check("disabled cache is a no-op (producer ran twice)", calls["n"] == 2)

    # Enable cache for the rest.
    os.environ["BIOEXEC_CACHE"] = cache_path

    # ── 1. genuine result stored + re-served without re-running ──
    calls["n"] = 0
    r1 = bt._cached_call("ns", "key1", prod_ok)
    r2 = bt._cached_call("ns", "key1", prod_ok)
    check("hit returns cached value", r1 == {"v": 42} and r2 == {"v": 42})
    check("hit does NOT re-run producer (1 call for 2 lookups)", calls["n"] == 1)

    # ── 2. genuine None is cached ──
    none_calls = {"n": 0}
    def prod_none():
        none_calls["n"] += 1
        return None
    bt._cached_call("ns", "absent", prod_none)
    bt._cached_call("ns", "absent", prod_none)
    check("genuine None is cached (producer ran once)", none_calls["n"] == 1)

    # ── 3. transient failure returns None but is NOT cached ──
    err_calls = {"n": 0}
    def prod_err():
        err_calls["n"] += 1
        raise RuntimeError("simulated network timeout")
    e1 = bt._cached_call("ns", "flaky", prod_err)
    e2 = bt._cached_call("ns", "flaky", prod_err)
    check("transient error returns None", e1 is None and e2 is None)
    check("transient error is NOT cached (producer retried)", err_calls["n"] == 2)

    # then a later success for the same key is cached normally
    def prod_recover():
        return {"v": "recovered"}
    ok = bt._cached_call("ns", "flaky", prod_recover)
    check("recovery after transient error is served", ok == {"v": "recovered"})

    # ── TTL: expired entry is a miss ──
    os.environ["BIOEXEC_CACHE_TTL"] = "0.0"   # 0 disables expiry per code (>0 guard) — use tiny instead
    # Re-import-free: exercise via the module constant.
    prev_ttl = bt._CACHE_TTL
    bt._CACHE_TTL = 0.001
    import time as _t
    ttl_calls = {"n": 0}
    def prod_ttl():
        ttl_calls["n"] += 1
        return {"v": "x"}
    bt._cached_call("ns", "ttlkey", prod_ttl)
    _t.sleep(0.01)
    bt._cached_call("ns", "ttlkey", prod_ttl)
    check("expired entry (TTL) is a miss (producer re-ran)", ttl_calls["n"] == 2)
    bt._CACHE_TTL = prev_ttl
    os.environ.pop("BIOEXEC_CACHE_TTL", None)

    os.environ.pop("BIOEXEC_CACHE", None)
    total = 9
    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
