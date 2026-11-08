"""Semantic Scholar paper recommendations: papers that sit next to the source paper.

Given the paper being analysed, Semantic Scholar's Recommendations API returns papers close to it
in its citation/embedding graph. Here that list is CONTEXT for two later steps: matching each
source claim to related work, and giving each competing hypothesis something outside the
manuscript to be checked against.

What this is NOT: independent confirmation. Recommended papers are neighbours of the seed, so
they share its field, often its authors, and sometimes cite it. Every record is tagged
`origin="semantic_scholar_recommendation"`, and downstream code keeps it on its own axis
("related_literature"), apart from the Europe PMC search results ("independent_literature").

Endpoints (https://api.semanticscholar.org/api-docs/recommendations):
  GET /recommendations/v1/papers/forpaper/{paper_id}?from=recent|all-cs&limit<=500&fields=...
  POST /recommendations/v1/papers/   (positivePaperIds / negativePaperIds)
Note the `from` pool: "recent" is the default and "all-cs" is computer science only, so for
biomedical papers only the recent pool is meaningful and older neighbours will not appear.
Resolving the seed from a title uses the Graph API's /graph/v1/paper/search/match (not part of
the recommendations spec; check its current contract before relying on it).

Controlled by cfg["semantic_scholar"]["enabled"] (enabled by default for real runs).
The seed title leaves the machine. Never
raises into the run: failures come back as a status string so the report can say what happened.
Set S2_API_KEY in the environment for a higher rate limit; never write it into a config file.
"""
from __future__ import annotations

import os
import re
import time
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

API = "https://api.semanticscholar.org"
HOST = "api.semanticscholar.org"          # what to pass to netguard's extra_allow
FIELDS = "title,abstract,year,venue,externalIds,authors,url,citationCount"
_MIN_GAP = 1.0                            # seconds between calls; the unauthenticated pool is shared
_last_call = [0.0]
ORIGIN = "semantic_scholar_recommendation"

GetFn = Callable[[str, Optional[Dict[str, Any]]], Dict[str, Any]]


class SemanticScholarError(RuntimeError):
    pass


def enabled(cfg: Dict[str, Any]) -> bool:
    from .config import public_api_enabled
    return public_api_enabled(cfg, "semantic_scholar")


def http_json(url: str, params: Optional[Dict[str, Any]] = None, *, timeout: float = 30.0,
              retries: int = 3) -> Dict[str, Any]:
    """One GET with polite spacing and backoff on 429/5xx. Raises SemanticScholarError.

    Never degrades to {}: an empty answer from a failed call would read as "nothing related".
    """
    full = url + ("?" + urllib.parse.urlencode(params) if params else "")
    headers = {"User-Agent": "onko-loop/0.2"}
    key = os.environ.get("S2_API_KEY")
    if key:
        headers["x-api-key"] = key
    last: Exception | None = None
    for attempt in range(retries):
        wait = _MIN_GAP - (time.monotonic() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()
        try:
            response = requests.get(full, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as e:
            last = e
            status = e.response.status_code if e.response is not None else None
            if status in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2.0 * (2 ** attempt))
                continue
            break
        except Exception as e:                  # network, guard, malformed JSON
            last = e
            break
    raise SemanticScholarError(f"Semantic Scholar request failed: {type(last).__name__}: {last}")


def _norm_title(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def title_similarity(a: str, b: str) -> float:
    ta, tb = set(_norm_title(a).split()), set(_norm_title(b).split())
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def resolve_seed(title: str = "", *, doi: str = "", pmid: str = "", min_similarity: float = 0.6,
                 get: GetFn = http_json) -> Dict[str, Any]:
    """Identify the seed paper. A DOI or PMID is trusted; a title must match closely.

    The title in a PDF is read by heuristics and is sometimes a journal banner, so a weak match
    is an ERROR, not a guess. Recommendations seeded from the wrong paper are worse than none.
    """
    if doi:
        return {"paper_id": f"DOI:{doi}", "method": "doi", "matched_title": title, "similarity": 1.0}
    if pmid:
        return {"paper_id": f"PMID:{pmid}", "method": "pmid", "matched_title": title, "similarity": 1.0}
    if not (title or "").strip():
        raise SemanticScholarError("no title, DOI or PMID to identify the seed paper")
    payload = get(f"{API}/graph/v1/paper/search/match",
                  {"query": title.strip()[:300], "fields": "title,year,externalIds"})
    rows = payload.get("data") or []
    if not rows:
        raise SemanticScholarError(f"no Semantic Scholar match for title: {title[:80]!r}")
    best = rows[0]
    sim = title_similarity(title, best.get("title", ""))
    if sim < min_similarity:
        raise SemanticScholarError(
            f"closest title {best.get('title', '')[:80]!r} is too different (similarity {sim:.2f} "
            f"< {min_similarity}); not using it as the seed")
    return {"paper_id": best.get("paperId", ""), "method": "title", "similarity": round(sim, 3),
            "matched_title": best.get("title", "")}


def _record(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    title = str(row.get("title") or "").strip().rstrip(".")
    pid = str(row.get("paperId") or "")
    if not title or not pid:
        return None
    ext = row.get("externalIds") or {}
    doi, pmid = str(ext.get("DOI") or ""), str(ext.get("PubMed") or "")
    ident = f"PMID:{pmid}" if pmid else (f"DOI:{doi}" if doi else f"S2:{pid[:10]}")
    abstract = str(row.get("abstract") or "").strip()
    year, venue = str(row.get("year") or ""), str(row.get("venue") or "")
    return {
        "source": f"{ident} — {title} ({venue} {year})".strip() + " [Semantic Scholar recommendation]",
        "text": abstract or title,
        "has_abstract": bool(abstract),
        "retrieval_score": 0.0,
        "origin": ORIGIN,
        "paper_id": pid, "doi": doi, "pmid": pmid, "year": year,
        "title": title,
        "authors": [str(a.get("name", "")) for a in (row.get("authors") or []) if a.get("name")][:12],
        "url": str(row.get("url") or f"https://www.semanticscholar.org/paper/{pid}"),
    }


def recommend(paper_id: str, *, limit: int = 20, pool: str = "recent",
              seed_title: str = "", get: GetFn = http_json) -> List[Dict[str, Any]]:
    """Recommendations for one seed, as retriever-shaped records. The seed itself is removed."""
    if pool not in ("recent", "all-cs"):
        raise SemanticScholarError(f"unsupported recommendation pool {pool!r}")
    url = f"{API}/recommendations/v1/papers/forpaper/{urllib.parse.quote(paper_id, safe=':')}"
    payload = get(url, {"from": pool, "limit": max(1, min(int(limit), 500)), "fields": FIELDS})
    out, seen = [], set()
    for row in payload.get("recommendedPapers") or []:
        rec = _record(row)
        if rec is None or rec["paper_id"] == paper_id or rec["paper_id"] in seen:
            continue
        # The API should not return the seed, but a near-duplicate preprint of it can slip in.
        if seed_title and title_similarity(seed_title, rec["title"]) >= 0.95:
            continue
        seen.add(rec["paper_id"])
        out.append(rec)
    return out


def related_for_titles(cfg: Dict[str, Any], titles: List[str], *, dois: Optional[List[str]] = None,
                       get: GetFn = http_json) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Recommendations for up to two seed papers. Returns (records, info). Never raises."""
    s2 = cfg.get("semantic_scholar") or {}
    limit = int(s2.get("max_results", 20))
    pool = str(s2.get("pool", "recent"))
    min_sim = float(s2.get("min_title_similarity", 0.6))
    info: Dict[str, Any] = {"status": "ok", "pool": pool, "seeds": [], "errors": [],
                            "independence_note": "recommended papers are neighbours of the source paper "
                                                 "in the citation graph: context, not independent confirmation"}
    records: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for i, title in enumerate(titles[:2]):
        doi = (dois or [""] * 2)[i] if dois and i < len(dois) else ""
        try:
            seed = resolve_seed(title, doi=doi, min_similarity=min_sim, get=get)
            recs = recommend(seed["paper_id"], limit=limit, pool=pool, seed_title=title, get=get)
            info["seeds"].append({**seed, "n_recommended": len(recs)})
            for r in recs:
                if r["paper_id"] not in seen:
                    seen.add(r["paper_id"])
                    records.append(r)
        except SemanticScholarError as e:
            info["errors"].append(f"{title[:60]!r}: {e}")
    records = records[:limit]
    if info["errors"] and not records:
        info["status"] = "unavailable: " + "; ".join(info["errors"])[:400]
    elif info["errors"]:
        info["status"] = "partial"
    elif not records:
        info["status"] = "no_recommendations_found"
    info["n_records"] = len(records)
    info["n_with_abstract"] = sum(1 for r in records if r.get("has_abstract"))
    return records, info


_STOP = {"about", "after", "against", "associated", "association", "between", "cancer", "could",
         "effect", "expression", "finding", "human", "increased", "paper", "patients", "result",
         "results", "study", "through", "using", "which", "within", "these", "their", "tumor",
         "tumour", "cells", "cell", "analysis", "data"}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z][a-z0-9-]{4,}", str(text or "").lower()) if t not in _STOP}


def rank_for_text(text: str, records: List[Dict[str, Any]], *, k: int = 3,
                  min_overlap: int = 2) -> List[Dict[str, Any]]:
    """The records whose abstracts share the most content words with `text`.

    Lexical on purpose: it is a cheap, inspectable first filter. The model then decides whether a
    kept record supports or contradicts anything. Records without an abstract are skipped, since
    a title alone cannot support or contradict a prediction.
    """
    want = _tokens(text)
    scored = []
    for r in records:
        if not r.get("has_abstract", True):
            continue
        overlap = len(want & _tokens(r.get("text", "") + " " + r.get("title", "")))
        if overlap >= min_overlap:
            scored.append((overlap, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [dict(r, match_overlap=o) for o, r in scored[:k]]
