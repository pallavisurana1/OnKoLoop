"""Semantic Scholar client for OnKoLoop: paper search, snippet search, recommendations.

Put this file at generator/onkoloop/s2_client.py.

- Sends the API key from S2_API_KEY (or SEMANTIC_SCHOLAR_API_KEY) as the `x-api-key` header.
- Spaces requests (default 1.1 s apart with a key, 3 s without; override S2_MIN_INTERVAL) and
  retries 429 / 5xx with exponential backoff, so batch runs on the cluster stay under the limit.
- Caches responses on disk (S2_CACHE_DIR, default ~/.cache/onkoloop/s2) so repeated runs and
  replicates do not re-query the API; results are reproducible within a study.
- Never raises on network trouble: functions return [] and record the error in `last_error`,
  because related literature is optional context and must not stop a hypothesis run.

  from onkoloop.s2_client import S2Client
  s2 = S2Client()
  s2.search_papers("IDO1 epacadostat ovarian cancer", limit=5)
  s2.search_snippets("epacadostat increases CD8 T cell infiltration", limit=5)
  s2.recommend_for_paper("PMID:33298454", limit=10)     # also accepts S2 paperId / DOI:...
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

GRAPH = "https://api.semanticscholar.org/graph/v1"
RECS = "https://api.semanticscholar.org/recommendations/v1"
PAPER_FIELDS = "paperId,externalIds,title,abstract,year,venue,citationCount,url,publicationTypes"
SNIPPET_FIELDS = "snippet.text,snippet.snippetKind,snippet.section"


class S2Client:
    _lock = threading.Lock()
    _last = 0.0

    def __init__(self, api_key: Optional[str] = None, *, timeout: float = 30, max_retries: int = 5,
                 min_interval: Optional[float] = None, cache_dir: Optional[str] = None,
                 session: Optional[requests.Session] = None):
        self.api_key = api_key or os.getenv("S2_API_KEY") or os.getenv("SEMANTIC_SCHOLAR_API_KEY") or ""
        self.timeout, self.max_retries = timeout, max_retries
        default_gap = 1.1 if self.api_key else 3.0
        self.min_interval = float(os.getenv("S2_MIN_INTERVAL", min_interval if min_interval is not None else default_gap))
        cache = cache_dir or os.getenv("S2_CACHE_DIR") or str(Path.home() / ".cache" / "onkoloop" / "s2")
        self.cache = Path(cache) if cache.lower() not in {"", "0", "off", "none"} else None
        self.session = session or requests.Session()
        self.last_error: Optional[str] = None
        self.calls = 0

    # ------------------------------------------------------------------ transport
    def _headers(self) -> Dict[str, str]:
        h = {"User-Agent": "onkoloop/0.3 (academic research)"}
        if self.api_key:
            h["x-api-key"] = self.api_key
        return h

    def _wait_turn(self) -> None:
        with S2Client._lock:
            gap = S2Client._last + self.min_interval - time.time()
            if gap > 0:
                time.sleep(gap)
            S2Client._last = time.time()

    def _cache_path(self, url: str, params: Dict[str, Any]) -> Optional[Path]:
        if not self.cache:
            return None
        key = hashlib.sha256(json.dumps([url, sorted(params.items())], default=str).encode()).hexdigest()[:32]
        return self.cache / f"{key}.json"

    def _get(self, url: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        params = {k: v for k, v in params.items() if v is not None}
        cpath = self._cache_path(url, params)
        if cpath and cpath.is_file():
            try:
                return json.loads(cpath.read_text())
            except Exception:
                pass
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            self._wait_turn()
            try:
                r = self.session.get(url, params=params, headers=self._headers(), timeout=self.timeout)
                self.calls += 1
            except requests.RequestException as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                r = None
            if r is not None and r.status_code == 200:
                data = r.json()
                if cpath:
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_text(json.dumps(data))
                self.last_error = None
                return data
            if r is not None and r.status_code == 404:
                self.last_error = "404 not found"
                return None
            if r is not None and r.status_code not in (429, 500, 502, 503, 504):
                self.last_error = f"HTTP {r.status_code}: {r.text[:200]}"
                return None
            if r is not None:
                self.last_error = f"HTTP {r.status_code}"
                retry_after = r.headers.get("Retry-After")
                if retry_after and str(retry_after).isdigit():
                    delay = max(delay, float(retry_after))
            if attempt < self.max_retries:
                time.sleep(delay)
                delay = min(delay * 2, 60)
        return None

    # ------------------------------------------------------------------ endpoints
    def search_papers(self, query: str, *, limit: int = 10, year: Optional[str] = None,
                      fields_of_study: Optional[str] = "Medicine,Biology",
                      fields: str = PAPER_FIELDS) -> List[Dict[str, Any]]:
        """GET /graph/v1/paper/search: relevance-ranked papers for a keyword query.
        Hyphens are replaced with spaces (the API returns nothing for hyphenated terms)."""
        data = self._get(f"{GRAPH}/paper/search", {
            "query": " ".join(query.replace("-", " ").split())[:300], "limit": max(1, min(limit, 100)),
            "fields": fields, "year": year, "fieldsOfStudy": fields_of_study})
        return (data or {}).get("data", []) or []

    def search_snippets(self, query: str, *, limit: int = 10, paper_ids: Optional[List[str]] = None,
                        year: Optional[str] = None, fields_of_study: Optional[str] = "Medicine,Biology",
                        fields: str = SNIPPET_FIELDS) -> List[Dict[str, Any]]:
        """GET /graph/v1/snippet/search: ~500-word passages from paper text that best match a
        claim. Returns [{"text", "section", "kind", "score", "paper": {corpusId, title, ...}}]."""
        data = self._get(f"{GRAPH}/snippet/search", {
            "query": query[:500], "limit": max(1, min(limit, 1000)), "fields": fields,
            "paperIds": ",".join(paper_ids[:100]) if paper_ids else None,
            "year": year, "fieldsOfStudy": fields_of_study})
        out = []
        for row in (data or {}).get("data", []) or []:
            snip = row.get("snippet") or {}
            out.append({"text": snip.get("text", ""), "section": snip.get("section"),
                        "kind": snip.get("snippetKind"), "score": row.get("score"),
                        "paper": row.get("paper") or {}})
        return out

    def recommend_for_paper(self, paper_id: str, *, limit: int = 10, pool: str = "recent",
                            fields: str = PAPER_FIELDS) -> List[Dict[str, Any]]:
        """GET /recommendations/v1/papers/forpaper/{paper_id}: papers related to one paper.
        paper_id may be an S2 paperId, 'PMID:<id>', 'DOI:<doi>', 'CorpusId:<id>' etc.
        pool: 'recent' (default) or 'all-cs' (computer science only; not useful for biomedicine)."""
        data = self._get(f"{RECS}/papers/forpaper/{paper_id}",
                         {"limit": max(1, min(limit, 500)), "from": pool, "fields": fields})
        return (data or {}).get("recommendedPapers", []) or []

    def match_title(self, title: str, *, fields: str = PAPER_FIELDS) -> Optional[Dict[str, Any]]:
        """GET /graph/v1/paper/search/match: best single title match (to get a paperId)."""
        data = self._get(f"{GRAPH}/paper/search/match", {"query": title[:300], "fields": fields})
        rows = (data or {}).get("data") or []
        return rows[0] if rows else None


def main() -> int:
    """Quick live check: python -m onkoloop.s2_client "IDO1 epacadostat ovarian cancer" """
    import sys
    q = " ".join(sys.argv[1:]) or "IDO1 epacadostat ovarian cancer"
    s2 = S2Client(cache_dir="off")
    print(f"API key: {'set' if s2.api_key else 'NOT set (shared pool, expect 429s)'}")
    papers = s2.search_papers(q, limit=3)
    print(f"paper/search: {len(papers)} results {s2.last_error or ''}")
    for p in papers:
        print(f"  {p.get('year')}  {p.get('title')}")
    snips = s2.search_snippets(q, limit=2)
    print(f"snippet/search: {len(snips)} results {s2.last_error or ''}")
    for s in snips:
        print(f"  [{s['paper'].get('title', '')[:60]}] {s['text'][:160]!r}")
    if papers:
        recs = s2.recommend_for_paper(papers[0]["paperId"], limit=3)
        print(f"recommendations: {len(recs)} results {s2.last_error or ''}")
        for p in recs:
            print(f"  {p.get('year')}  {p.get('title')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
