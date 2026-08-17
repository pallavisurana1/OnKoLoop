"""Tests for the mode-G shared download cache (download_cache.py + discovery.download's wrap).

Every test isolates BIOEXEC_DL_CACHE to a fresh temp directory — this module must never touch
the real ~/.cache/bioexec_downloads during tests (that was a real regression: a persistent
default cache location bled state across unrelated test runs and broke test_discovery.py's
ceiling test, which is why the module is disabled-by-default / opt-in in the first place).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from . import download_cache as DLC

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


def _run() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="bioexec_dlcache_test_"))
    orig_env = os.environ.get("BIOEXEC_DL_CACHE")

    try:
        # ── disabled by default (unset) ─────────────────────────────────────────
        os.environ.pop("BIOEXEC_DL_CACHE", None)
        check("disabled when unset", DLC.cache_dir() is None)
        check("lookup is a clean miss when disabled", DLC.lookup("http://x/y") is None)

        os.environ["BIOEXEC_DL_CACHE"] = "0"
        check("disabled when explicitly '0'", DLC.cache_dir() is None)

        # ── enabled via env var ─────────────────────────────────────────────────
        cache_root = tmp / "cache"
        os.environ["BIOEXEC_DL_CACHE"] = str(cache_root)
        check("enabled path matches the env var", DLC.cache_dir() == cache_root)

        # store + lookup round-trip
        src = tmp / "matrix.tsv.gz"
        src.write_bytes(b"fake matrix bytes" * 1000)
        sha = "deadbeef" * 8
        size = src.stat().st_size
        url = "https://example.org/TcgaTargetGtex_rsem_isoform_tpm.gz"
        DLC.store(url, src, sha, size)

        hit = DLC.lookup(url)
        check("lookup finds a stored entry", hit is not None)
        check("lookup returns the right sha256", hit.sha256 == sha)
        check("lookup returns the right size", hit.size == size)

        # a different URL is a genuine miss
        check("a different URL is a miss", DLC.lookup("https://example.org/other.gz") is None)

        # ── fetch_into: hardlink/copy semantics ─────────────────────────────────
        dest = tmp / "h2" / "staged.gz"
        got = DLC.fetch_into(url, dest)
        check("fetch_into reports a hit", got is not None)
        check("fetch_into materializes the file at dest", dest.is_file())
        check("materialized content matches", dest.read_bytes() == src.read_bytes())

        # a SECOND hypothesis's dest gets served from the SAME cache entry (the whole point —
        # one network fetch, reused across hypotheses) without touching the network.
        dest2 = tmp / "h5" / "staged_again.gz"
        got2 = DLC.fetch_into(url, dest2)
        check("a second hypothesis's fetch_into also hits", got2 is not None)
        check("second destination also gets the bytes", dest2.read_bytes() == src.read_bytes())

        # ── corruption / eviction is an honest miss, never a false hit ──────────
        # truncate the cached file behind the manifest's back
        cached_path = cache_root / f"{DLC._key(url)}_{src.name}"
        check("the cached file itself exists", cached_path.is_file())
        cached_path.write_bytes(b"truncated")
        check("a size-mismatched cache entry is a miss, not a false hit",
              DLC.lookup(url) is None)

        # ── discovery.download wraps this transparently ─────────────────────────
        from . import discovery as D

        cache_root2 = tmp / "cache2"
        os.environ["BIOEXEC_DL_CACHE"] = str(cache_root2)

        calls = {"n": 0}
        real_raw = D._download_raw

        def _counting_raw(url, dest, max_bytes=D.MAX_BYTES_DEFAULT, timeout=300.0):
            calls["n"] += 1
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"real network bytes")
            import hashlib
            h = hashlib.sha256(dest.read_bytes()).hexdigest()
            return True, "downloaded", dest.stat().st_size, h

        D._download_raw = _counting_raw
        try:
            u = "https://example.org/onefile.tsv"
            ok1, detail1, n1, sha1 = D.download(u, tmp / "d1" / "f.tsv")
            check("first call hits the network", calls["n"] == 1 and ok1)
            check("first call is not reported as a cache hit", "cache" not in detail1)

            ok2, detail2, n2, sha2 = D.download(u, tmp / "d2" / "f.tsv")
            check("second call for the SAME url does NOT touch the network again",
                  calls["n"] == 1, calls)
            check("second call IS reported as a cache hit", "cache" in detail2, detail2)
            check("second call's bytes match the first", (tmp / "d2" / "f.tsv").read_bytes()
                  == (tmp / "d1" / "f.tsv").read_bytes())
            check("sha256 matches across cache hit and original", sha1 == sha2)

            ok3, detail3, n3, sha3 = D.download("https://example.org/different.tsv",
                                                tmp / "d3" / "g.tsv")
            check("a DIFFERENT url still hits the network", calls["n"] == 2, calls)
        finally:
            D._download_raw = real_raw

    finally:
        if orig_env is None:
            os.environ.pop("BIOEXEC_DL_CACHE", None)
        else:
            os.environ["BIOEXEC_DL_CACHE"] = orig_env
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{_total - _failures}/{_total} passed"
          + ("" if not _failures else f"  — {_failures} FAILURE(S)"))
    return 1 if _failures else 0


if __name__ == "__main__":
    import sys
    sys.exit(_run())
