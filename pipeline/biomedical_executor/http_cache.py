"""Transport-level HTTP caching shim — the general data-access socket.

One interception point under *all* outbound ``requests`` traffic, so every tool
(the executor's own **and** Biomni's ~40 API tools, which call ``requests``
directly) becomes offline-capable-on-repeat and reproducible with zero per-tool
wrapping. This is the "build the socket, not the vertical" layer described in
``docs/Data_Access_Tiering.md`` §5.

Complements the function-level ``biomedical_tools._cached_call`` (which only
covers call sites that opt in); this shim needs no cooperation from tool authors.

Behaviour (all env-gated; a no-op unless ``BIOEXEC_CACHE`` is set, exactly like
the function cache):

  * First call to a data host goes out (through the ambient proxy); the 2xx
    response is stored keyed on ``(method, host, path, sorted-query, body)``.
  * Repeats within the host's tier TTL are served from disk — no network.
  * ``BIOEXEC_HTTP_MODE=pinned`` refuses live data calls and serves cache only,
    raising ``OfflineCacheMiss`` on a miss → surfaces exactly which live
    dependency isn't staged (reproducible-run mode).
  * Tier (a property of the *source*, not any task) drives revalidation:
    T0/T1 long, T2 weekly, T3 always-revalidate. Unknown host → T3.
  * LLM / infra / code hosts (Ollama, OpenRouter, OpenAI, GitHub, PyPI, HF, the
    proxy, the Biomni data-lake bucket) are **never** cached — always pass
    through, in every mode. Pinning pins *data*, never the model.
  * Every cache miss is logged (plain text) so remaining live deps stay visible.
  * A run manifest records, per host, the tier / hit / miss / version actually
    served — generated from traffic, not from any task config.

stdlib + ``requests`` only (``requests`` is the thing we intercept). Shares the
same SQLite file as the function cache (``BIOEXEC_CACHE``), in its own table.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import threading
import time as _time
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlparse

import requests
from requests.structures import CaseInsensitiveDict
from requests.utils import get_encoding_from_headers

__all__ = ["HTTPCache", "OfflineCacheMiss", "install", "uninstall", "get_cache"]


class OfflineCacheMiss(RuntimeError):
    """Raised in pinned mode when a data host is not present in the cache."""


# ── Tier table: host → volatility tier (docs/Data_Access_Tiering.md §3). ──────
# Tier is a property of the data source only; no task weighting. Unknown → T3.
_TIER = {
    # T0 — frozen
    "api.genome.ucsc.edu": "T0",
    # T1 — versioned releases
    "rest.ensembl.org": "T1", "www.ensembl.org": "T1",
    "gnomad.broadinstitute.org": "T1",
    "rest.uniprot.org": "T1",
    "rest.kegg.jp": "T1",
    "reactome.org": "T1",
    "string-db.org": "T1", "version-12-0.string-db.org": "T1",
    "data.rcsb.org": "T1", "files.rcsb.org": "T1", "search.rcsb.org": "T1",
    "alphafold.ebi.ac.uk": "T1",
    "jaspar.elixir.no": "T1", "jaspar.genereg.net": "T1",
    "www.encodeproject.org": "T1", "screen-beta-api.wenglab.org": "T1",
    "api.platform.opentargets.org": "T1",
    "api.monarchinitiative.org": "T1",
    "pubchem.ncbi.nlm.nih.gov": "T1",
    "www.ebi.ac.uk": "T1",
    # T2 — rolling dumps.  NOTE: eutils serves both stable gene data (T2) and
    # live literature search (T3); host-level tiering can't split them, so we
    # tier it T2 (a ≤1-week-old PubMed search is fine and *more* reproducible).
    "eutils.ncbi.nlm.nih.gov": "T2",
    "clinicaltrials.gov": "T2",
    "api.fda.gov": "T2", "dailymed.nlm.nih.gov": "T2",
    "www.cbioportal.org": "T2",
    # T3 — live (explicit; unknown hosts also default here)
    "doi.org": "T3", "export.arxiv.org": "T3", "arxiv.org": "T3",
    "scholar.google.com": "T3", "www.google.com": "T3",
    "iupred2a.elte.hu": "T3", "services.healthtech.dtu.dk": "T3",
    "regulomedb.org": "T3", "remap.univ-amu.fr": "T3",
    "www.marinespecies.org": "T3", "paleobiodb.org": "T3",
    "apiv3.iucnredlist.org": "T3", "phenome.jax.org": "T3",
    "phenomedoc.jax.org": "T3", "www.guidetopharmacology.org": "T3",
    "www.addgene.org": "T3", "zenodo.org": "T3",
    "repo-prod.prod.sagebase.org": "T3", "biomni.stanford.edu": "T3",
}

# Seconds a cached entry stays "fresh" per tier. None = never expires; 0 = always
# revalidate in live mode (but still stored, so pinned/offline replay works).
_TIER_TTL = {"T0": None, "T1": 365 * 86400, "T2": 7 * 86400, "T3": 0}

# Hosts that must NEVER be cached — the model brain, local infra, the proxy, and
# code/model fetches (those are pre-staged into the image, not cache-replayed).
_NEVER_CACHE = {
    "localhost", "127.0.0.1", "0.0.0.0", "::1",
    "openrouter.ai", "api.openai.com", "api.anthropic.com",
    "github.com", "raw.githubusercontent.com", "codeload.github.com",
    "pypi.org", "files.pythonhosted.org", "gitlab.mpcdf.mpg.de",
    "huggingface.co", "cdn-lfs.huggingface.co",
    "proxy.alcf.anl.gov",
    "biomni-release.s3.amazonaws.com",
}

_CACHEABLE_METHODS = {"GET", "POST", "HEAD"}
# Headers dropped before storing: body is stored already-decoded, so keeping
# these would make a reconstructed response try to re-decode / mislead length.
_STRIP_HEADERS = {"content-encoding", "transfer-encoding", "content-length"}


def _host_from_url(url: Optional[str]) -> str:
    try:
        return (urlparse(url).hostname or "").lower()
    except Exception:
        return ""


def _llm_hosts_from_env() -> set[str]:
    """Never-cache the configured model endpoints (whatever backend is in use)."""
    hosts: set[str] = set()
    for var in ("BIOMNI_CUSTOM_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE",
                "OLLAMA_URL", "OLLAMA_HOST", "ARGO_BASE_URL"):
        val = os.environ.get(var)
        if not val:
            continue
        # OLLAMA_HOST may be a bare "host:port" without scheme.
        h = _host_from_url(val if "://" in val else "http://" + val)
        if h:
            hosts.add(h)
    return hosts


class HTTPCache:
    """A transparent memoizing cache installed over ``requests.Session.send``."""

    def __init__(
        self,
        cache_path: Optional[str] = None,
        mode: Optional[str] = None,
        body_limit_mb: float = 25.0,
        misslog: Optional[str] = None,
        extra_nocache_hosts: Optional[set[str]] = None,
    ) -> None:
        self.cache_path = cache_path or os.environ.get("BIOEXEC_CACHE")
        self.mode = (mode or os.environ.get("BIOEXEC_HTTP_MODE") or "live").lower()
        # BIOEXEC_CACHE is a sqlite FILE path, not a directory. Pointed at a directory,
        # sqlite3.connect() fails, _conn() returns None, and the shim reports enabled while
        # caching nothing — a silently uncached "cached" run. Refuse it at construction.
        if self.cache_path and os.path.isdir(self.cache_path):
            raise ValueError(
                f"BIOEXEC_CACHE must be a sqlite FILE path, but is a directory: "
                f"{self.cache_path}. Use e.g. {os.path.join(self.cache_path, 'bioexec.sqlite')} "
                f"(the IWC workflow catalog is a separate DIRECTORY, set via BIOEXEC_IWC_CACHE).")
        self.enabled = bool(self.cache_path)
        self.body_limit = int(body_limit_mb * 1024 * 1024)
        self.nocache_hosts = set(_NEVER_CACHE) | _llm_hosts_from_env() | (extra_nocache_hosts or set())
        self.misslog = misslog or (
            os.path.join(os.path.dirname(self.cache_path), "http_cache_misses.log")
            if self.cache_path else None
        )
        self._orig_send = None            # saved requests.Session.send
        self._lock = threading.Lock()
        self._table_ready = False
        # manifest: host -> {tier, hits, misses, version, first_seen, statuses}
        self._manifest: dict[str, dict] = {}

    # ── classification ────────────────────────────────────────────────────
    def tier_for(self, host: str) -> str:
        return _TIER.get(host, "T3")

    def _fresh(self, ts: float, tier: str) -> bool:
        ttl = _TIER_TTL.get(tier, 0)
        if ttl is None:
            return True
        if ttl <= 0:
            return False
        return (_time.time() - ts) < ttl

    def _should_cache_host(self, host: str) -> bool:
        return bool(host) and host not in self.nocache_hosts

    # ── key ───────────────────────────────────────────────────────────────
    @staticmethod
    def _key(method: str, url: str, body) -> str:
        p = urlparse(url)
        query = urlencode(sorted(parse_qsl(p.query, keep_blank_values=True)))
        canon = f"{method}\n{p.scheme}://{(p.hostname or '').lower()}{p.path}?{query}"
        if body:
            b = body if isinstance(body, (bytes, bytearray)) else str(body).encode("utf-8", "replace")
            canon += "\n" + hashlib.sha256(b).hexdigest()
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    # ── storage (shares BIOEXEC_CACHE sqlite file, own table) ─────────────
    def _conn(self) -> Optional[sqlite3.Connection]:
        if not self.cache_path:
            return None
        try:
            conn = sqlite3.connect(self.cache_path, timeout=5)
        except Exception:
            return None
        if not self._table_ready:
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS http_cache ("
                    "key TEXT PRIMARY KEY, host TEXT, method TEXT, url TEXT, "
                    "status INTEGER, reason TEXT, headers TEXT, body BLOB, "
                    "ts REAL, tier TEXT, version TEXT)"
                )
                conn.commit()
                self._table_ready = True
            except Exception:
                pass
        return conn

    def _get(self, key: str) -> Optional[dict]:
        conn = self._conn()
        if conn is None:
            return None
        try:
            cur = conn.execute(
                "SELECT status, reason, headers, body, ts, tier, version, url "
                "FROM http_cache WHERE key = ?", (key,))
            row = cur.fetchone()
        except Exception:
            return None
        finally:
            conn.close()
        if not row:
            return None
        return {"status": row[0], "reason": row[1], "headers": row[2],
                "body": row[3], "ts": row[4], "tier": row[5],
                "version": row[6], "url": row[7]}

    def _store(self, key, host, method, url, resp, tier, version) -> None:
        conn = self._conn()
        if conn is None:
            return
        headers = {k: v for k, v in resp.headers.items()
                   if k.lower() not in _STRIP_HEADERS}
        try:
            conn.execute(
                "INSERT OR REPLACE INTO http_cache "
                "(key, host, method, url, status, reason, headers, body, ts, tier, version) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (key, host, method, url, resp.status_code, resp.reason or "",
                 json.dumps(headers), sqlite3.Binary(resp.content or b""),
                 _time.time(), tier, version))
            conn.commit()
        except Exception:
            pass
        finally:
            conn.close()

    # ── response (re)construction ─────────────────────────────────────────
    @staticmethod
    def _reconstruct(row: dict, request) -> requests.Response:
        r = requests.Response()
        r.status_code = row["status"]
        r._content = row["body"] or b""
        r._content_consumed = True
        r.reason = row["reason"] or ""
        r.url = row["url"]
        r.request = request
        try:
            r.headers = CaseInsensitiveDict(json.loads(row["headers"]))
        except Exception:
            r.headers = CaseInsensitiveDict()
        r.encoding = get_encoding_from_headers(r.headers)
        r.headers["X-Bioexec-Cache"] = "HIT"
        return r

    # ── manifest + miss log ───────────────────────────────────────────────
    def _bump(self, host, tier, hit: bool, status=None, version=None) -> None:
        with self._lock:
            m = self._manifest.setdefault(
                host, {"tier": tier, "hits": 0, "misses": 0,
                       "version": None, "first_seen": datetime.now(timezone.utc).isoformat(),
                       "statuses": set()})
            m["hits" if hit else "misses"] += 1
            if status is not None:
                m["statuses"].add(status)
            if version and not m["version"]:
                m["version"] = version

    def _log_miss(self, tier, method, url) -> None:
        if not self.misslog:
            return
        line = f"{datetime.now(timezone.utc).isoformat()}\t{tier}\t{method}\t{url}\n"
        try:
            with open(self.misslog, "a") as fh:
                fh.write(line)
        except Exception:
            pass

    def manifest(self) -> dict:
        """Per-host {tier, hits, misses, version} of what was actually served."""
        with self._lock:
            return {h: {**v, "statuses": sorted(v["statuses"])}
                    for h, v in self._manifest.items()}

    # ── the interception point ────────────────────────────────────────────
    def _send(self, session, request, **kwargs):
        orig = self._orig_send
        # Disabled, non-HTTP, streaming (bulk download = mirror territory), or a
        # never-cache host → straight passthrough, no bookkeeping.
        if not self.enabled or kwargs.get("stream"):
            return orig(session, request, **kwargs)
        url = request.url or ""
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return orig(session, request, **kwargs)
        host = (parsed.hostname or "").lower()
        method = (request.method or "GET").upper()
        if not self._should_cache_host(host) or method not in _CACHEABLE_METHODS:
            return orig(session, request, **kwargs)

        tier = self.tier_for(host)
        key = self._key(method, url, request.body)
        row = self._get(key)

        # Pinned mode: serve any stored entry (ignore TTL); miss is fatal.
        if self.mode == "pinned":
            if row is not None:
                self._bump(host, tier, hit=True, status=row["status"])
                return self._reconstruct(row, request)
            self._log_miss(tier, method, url)
            self._bump(host, tier, hit=False)
            raise OfflineCacheMiss(
                f"pinned mode: {method} {url} (tier {tier}) not in cache — "
                f"stage this source or run in live mode")

        # Live mode: fresh hit → serve; else fetch.
        if row is not None and self._fresh(row["ts"], tier):
            self._bump(host, tier, hit=True, status=row["status"])
            return self._reconstruct(row, request)

        self._log_miss(tier, method, url)
        try:
            resp = orig(session, request, **kwargs)
        except Exception:
            if row is not None:          # network down → fall back to stale
                self._bump(host, tier, hit=True, status=row["status"])
                return self._reconstruct(row, request)
            self._bump(host, tier, hit=False)
            raise

        version = resp.headers.get("X-Ensembl-Schema") or resp.headers.get("Data-Release")
        self._bump(host, tier, hit=False, status=resp.status_code, version=version)
        # Only cache genuine successes of a bounded size. Failures are NOT cached
        # (transient 5xx/network must be retried), matching the function cache.
        if (200 <= resp.status_code < 300
                and len(resp.content or b"") <= self.body_limit):
            self._store(key, host, method, url, resp, tier, version)
        return resp

    # ── install / uninstall ───────────────────────────────────────────────
    def install(self) -> "HTTPCache":
        if self._orig_send is not None:
            return self                      # idempotent
        self._orig_send = requests.sessions.Session.send
        cache = self

        def _patched(session, request, **kwargs):
            return cache._send(session, request, **kwargs)

        requests.sessions.Session.send = _patched
        return self

    def uninstall(self) -> None:
        if self._orig_send is not None:
            requests.sessions.Session.send = self._orig_send
            self._orig_send = None

    @contextlib.contextmanager
    def installed(self):
        self.install()
        try:
            yield self
        finally:
            self.uninstall()


# ── module-level convenience (what the executor calls) ────────────────────────
_ACTIVE: Optional[HTTPCache] = None


def install(**kwargs) -> HTTPCache:
    """Install the shim over ``requests`` and return the singleton.

    Idempotent; safe to call once at executor start. No-op behaviour (pure
    passthrough) unless ``BIOEXEC_CACHE`` is set.
    """
    global _ACTIVE
    if _ACTIVE is None:
        _ACTIVE = HTTPCache(**kwargs)
    _ACTIVE.install()
    return _ACTIVE


def uninstall() -> None:
    global _ACTIVE
    if _ACTIVE is not None:
        _ACTIVE.uninstall()


def get_cache() -> Optional[HTTPCache]:
    return _ACTIVE
