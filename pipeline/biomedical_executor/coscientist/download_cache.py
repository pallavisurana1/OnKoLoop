"""A URL-keyed local cache for large files the Provider fetches LIVE (mode G, Why_Verdicts_Fail.md).

Distinct from `lake.py`'s `LakeCache` — that mirrors Biomni's fixed 76-file pre-staged set.
This caches OUR OWN live downloads (`discovery.download()`), so a source multiple hypotheses in
one paper independently need (the 4.47 GB Xena TCGA-GBM matrix showed up in both a TSProm h2
run and its acquisition retries) is fetched from the network exactly once — reused by hardlink
(falling back to a copy) into every hypothesis's own staging directory, and across runs on the
same machine, not re-streamed per hypothesis or per relaunch.

Plain text manifest, not a database — greppable, and it degrades to "just re-download" on any
corruption rather than blocking a run. Only ever stores a download that already succeeded
(`discovery.download` calls `store()` after `ok` is True), so a partial/truncated fetch never
enters the cache.

Env-gated like `http_cache`/`lake`, same posture and same reason: **disabled by default, opt-in
via `BIOEXEC_DL_CACHE=<dir>`.** Not a safety concern here (nothing sovereignty-sensitive), but a
correctness one — a persistent-by-default cache silently reused stale bytes across unrelated
test runs that happened to reuse a URL (a real regression caught by `test_discovery.py`'s
ceiling test). Opt-in means a run that wants the reuse asks for it explicitly, and every other
run (tests included) behaves exactly as if this module did not exist.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_MANIFEST_NAME = "manifest.tsv"


@dataclass
class CacheHit:
    path: Path
    sha256: str
    size: int


def _key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]


def cache_dir() -> Optional[Path]:
    """Where the cache lives, or None when disabled — the default. Opt in with
    `BIOEXEC_DL_CACHE=<dir>`; unset or `"0"` stays disabled (pure passthrough)."""
    raw = os.environ.get("BIOEXEC_DL_CACHE")
    if not raw or raw == "0":
        return None
    return Path(raw).expanduser()


def _manifest_path(d: Path) -> Path:
    return d / _MANIFEST_NAME


def _read_manifest(d: Path) -> dict[str, tuple[str, str, int]]:
    """`{url: (cached_relpath, sha256, size)}` — last entry for a URL wins (a re-store)."""
    p = _manifest_path(d)
    out: dict[str, tuple[str, str, int]] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) != 4:
            continue                             # a corrupt line is a skip, not a crash
        url, relpath, sha256, size_s = parts
        try:
            out[url] = (relpath, sha256, int(size_s))
        except ValueError:
            continue
    return out


def _append_manifest(d: Path, url: str, relpath: str, sha256: str, size: int) -> None:
    with _manifest_path(d).open("a", encoding="utf-8") as fh:
        fh.write(f"{url}\t{relpath}\t{sha256}\t{size}\n")


def lookup(url: str) -> Optional[CacheHit]:
    """A verified cache entry for `url`, or None on a miss. Never raises."""
    try:
        d = cache_dir()
        if d is None or not d.exists():
            return None
        relpath, sha256, size = _read_manifest(d).get(url, (None, None, None))
        if relpath is None:
            return None
        p = d / relpath
        # A missing or size-mismatched file is a corrupt/evicted entry — an honest miss, not a
        # false hit (the caller re-downloads; nothing here can silently serve wrong bytes).
        if not p.is_file() or p.stat().st_size != size:
            return None
        return CacheHit(path=p, sha256=sha256, size=size)
    except Exception:
        return None


def store(url: str, src: Path, sha256: str, size: int, *, log=None) -> None:
    """Record a freshly-succeeded download in the cache, keyed by its source URL. Best-effort —
    a failure here must never fail the download that just succeeded."""
    _log = log or (lambda m: None)
    try:
        d = cache_dir()
        if d is None:
            return
        d.mkdir(parents=True, exist_ok=True)
        relpath = f"{_key(url)}_{Path(src).name}"
        dest = d / relpath
        if not dest.exists():
            try:
                os.link(src, dest)               # same filesystem: instant, no extra disk space
            except OSError:
                shutil.copy2(src, dest)          # cross-device or no hardlink support: a real copy
        _append_manifest(d, url, relpath, sha256, size)
        _log(f"  [DL-CACHE] stored {Path(src).name} ({size:,} bytes) — reusable across "
             f"hypotheses and future runs")
    except Exception as e:
        _log(f"  [DL-CACHE] failed to store (non-fatal, the download itself already succeeded): "
             f"{type(e).__name__}: {e}")


def fetch_into(url: str, dest: Path, *, log=None) -> Optional[CacheHit]:
    """Serve a cache hit for `url` into `dest` (hardlink, falling back to a copy). Returns the
    hit on success, None on a miss OR if reuse fails for any reason (caller falls through to a
    real download — this must never be the reason a fetch fails)."""
    hit = lookup(url)
    if hit is None:
        return None
    _log = log or (lambda m: None)
    try:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        try:
            os.link(hit.path, dest)
        except OSError:
            shutil.copy2(hit.path, dest)
        _log(f"  [DL-CACHE] HIT — reused {hit.path.name} ({hit.size:,} bytes), no network")
        return hit
    except Exception as e:
        _log(f"  [DL-CACHE] hit but reuse failed ({type(e).__name__}: {e}); re-downloading")
        return None
