"""Real PubMed records as critic evidence (Europe PMC REST).

Why this exists
---------------
`HybridRetriever` searches the PAPER'S OWN CHUNKS. So the Evidence agent hands the
Critic passages from the very manuscript the hypothesis was derived from, and the
Critic's `support` and `novelty` scores are computed against a source that cannot
contradict the hypothesis and cannot know whether it is already published. That is
circular: a hypothesis restating the paper scores as well-supported and novel.

This module adds an INDEPENDENT axis — real, citable records from Europe PMC (which
indexes PubMed). Snippets are returned in the same shape the retriever emits
(`source` / `text` / `retrieval_score`), so the Evidence agent merges them without
any change to the Critic's prompt contract.

SOVEREIGNTY — read before enabling
----------------------------------
A search query is an OUTBOUND transmission. `search("<hypothesis-derived terms>")`
tells the remote index what you are working on, even though no file is uploaded.
The generator normally runs under `netguard.no_data_network`, which blocks exactly
this, so enabling PubMed evidence requires explicitly allowlisting the host — the
allowlist is the point: it makes the disclosure a stated decision rather than an
accident. Off by default.

Only PMID/DOI-bearing records are returned, so every score the Critic assigns can be
traced to something a reader can look up.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Dict, List

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
HOST = "www.ebi.ac.uk"          # what to pass to netguard's extra_allow


class PubMedError(RuntimeError):
    pass


def enabled(cfg: Dict[str, Any]) -> bool:
    return bool((cfg.get("pubmed") or {}).get("enabled", False))


def _get(params: Dict[str, Any], timeout: float = 30.0) -> Dict[str, Any]:
    """One Europe PMC call. Raises PubMedError on ANY failure — never degrades to {}.

    Every caller below depends on this: a swallowed network error here would be
    indistinguishable from "the literature contains nothing", which inflates novelty.
    """
    url = EUROPE_PMC + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "onko-loop/0.2"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as e:                      # network, guard, or malformed JSON
        raise PubMedError(f"Europe PMC query failed: {type(e).__name__}: {e}") from e


def count(query: str, timeout: float = 30.0) -> int:
    """Hit count only — one cheap call, used to screen terms and to verify date bounds."""
    q = (query or "").strip()
    if not q:
        return 0
    payload = _get({"query": q, "format": "json", "pageSize": 1}, timeout=timeout)
    return int(payload.get("hitCount") or 0)


def search(query: str, max_results: int = 5, timeout: float = 30.0) -> List[Dict[str, str]]:
    """Return retriever-shaped snippets for `query`. Raises rather than degrading.

    A silent [] here would let the Critic score against nothing and call it literature
    support, which is the failure this module exists to remove — so failures propagate.
    """
    q = (query or "").strip()
    if not q:
        return []
    payload = _get({
        "query": q, "format": "json", "resultType": "core",
        "pageSize": max(1, min(int(max_results), 25)),
    }, timeout=timeout)

    out: List[Dict[str, str]] = []
    for row in (payload.get("resultList") or {}).get("result") or []:
        pmid, doi = str(row.get("pmid") or ""), str(row.get("doi") or "")
        title = str(row.get("title") or "").strip().rstrip(".")
        abstract = str(row.get("abstractText") or "").strip()
        if not title or not (pmid or doi):      # must be checkable by a reader
            continue
        ident = f"PMID:{pmid}" if pmid else f"DOI:{doi}"
        year = str(row.get("pubYear") or "")
        journal = str((row.get("journalInfo") or {}).get("journal", {}).get("title", ""))
        url = (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid
               else f"https://doi.org/{doi}")
        out.append({
            "source": f"{ident} — {title} ({journal} {year})".strip(),
            "text": abstract or title,
            "retrieval_score": 1.0,
            "pmid": pmid,
            "doi": doi,
            "url": url,
            "retracted": row.get("isRetracted", False),
        })
    return out


def verify_identifiers(identifiers: List[Dict[str, str]],
                       timeout: float = 30.0) -> Dict[str, Dict[str, Any]]:
    """Resolve candidate PMID/DOI identifiers against exact Europe PMC records."""
    clauses = []
    requested = []
    for item in identifiers:
        pmid = str(item.get("pmid") or "").strip()
        doi = str(item.get("doi") or "").strip()
        if pmid and pmid.isdigit():
            clauses.append(f"EXT_ID:{pmid}")
            requested.append(("pmid", pmid))
        if doi and len(doi) <= 255:
            escaped = doi.replace("\\", "\\\\").replace('"', '\\"')
            clauses.append(f'DOI:"{escaped}"')
            requested.append(("doi", doi.lower()))
    if not clauses:
        return {}
    payload = _get({
        "query": " OR ".join(dict.fromkeys(clauses)),
        "format": "json",
        "resultType": "core",
        "pageSize": min(max(len(set(clauses)), 1), 200),
    }, timeout=timeout)
    verified: Dict[str, Dict[str, Any]] = {}
    for row in (payload.get("resultList") or {}).get("result") or []:
        pmid = str(row.get("pmid") or "").strip()
        doi = str(row.get("doi") or "").strip().lower()
        article = {
            "title": str(row.get("title") or "").strip(),
            "year": str(row.get("pubYear") or ""),
            "pmid": pmid,
            "doi": doi,
            "retracted": row.get("isRetracted", False),
        }
        if pmid:
            verified[f"pmid:{pmid}"] = article
        if doi:
            verified[f"doi:{doi}"] = article
    return {
        f"{kind}:{value}": verified[f"{kind}:{value}"]
        for kind, value in requested
        if f"{kind}:{value}" in verified
    }


def candidate_terms(hypothesis_statement: str, mechanism: str = "",
                    max_terms: int = 12) -> List[str]:
    """Ordered, de-duplicated content words from a hypothesis. No network.

    Deliberately lossy: the fewer words that leave the machine the better, and Europe
    PMC's relevance ranking does not improve with a whole paragraph pasted in.
    """
    import re
    stop = {"the", "a", "an", "of", "in", "and", "or", "is", "are", "to", "by", "with",
            "that", "this", "may", "be", "can", "for", "on", "as", "from", "it", "its",
            "we", "our", "was", "were", "has", "have", "which", "than", "then", "these"}
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{2,}", f"{hypothesis_statement} {mechanism}")
    seen, terms = set(), []
    for w in words:
        k = w.lower()
        if k in stop or k in seen:
            continue
        seen.add(k)
        terms.append(w)
        if len(terms) >= max_terms:
            break
    return terms


def query_for(hypothesis_statement: str, mechanism: str = "", max_terms: int = 12) -> str:
    """Build a compact query from a hypothesis. Kept for callers that want no network."""
    terms = candidate_terms(hypothesis_statement, mechanism, max_terms=max_terms)
    return " AND ".join(terms[:6]) if len(terms) >= 6 else " ".join(terms)


# ── date bounding ───────────────────────────────────────────────────────────────
# Europe PMC documents range syntax on FIRST_PDATE with full dates
# (`FIRST_PDATE:[2015-01-01 TO 3000-12-31]`). PUB_YEAR is documented for a SINGLE
# year; whether it accepts a range is not stated. We default to the documented field
# and expose `verify_date_bounding()` so the choice is settled by measurement on the
# machine that has network, not by assumption. See __main__ below.
DATE_FIELD = "FIRST_PDATE"


def _year_clause(year_min: int | None = None, year_max: int | None = None,
                 field: str = "") -> str:
    field = field or DATE_FIELD
    if year_min is None and year_max is None:
        return ""
    if field == "PUB_YEAR":
        lo = str(int(year_min)) if year_min is not None else "1800"
        hi = str(int(year_max)) if year_max is not None else "3000"
    else:
        lo = f"{int(year_min)}-01-01" if year_min is not None else "1800-01-01"
        hi = f"{int(year_max)}-12-31" if year_max is not None else "3000-12-31"
    return f"{field}:[{lo} TO {hi}]"


def _compose(terms: List[str], year_clause: str = "") -> str:
    body = " AND ".join(terms)
    if len(terms) > 1:
        body = f"({body})"
    return f"{body} AND {year_clause}" if year_clause else body


def verify_date_bounding(probe: str = "cancer", year_min: int = 2022,
                         field: str = "", timeout: float = 30.0) -> Dict[str, Any]:
    """Confirm the remote date filter is APPLIED rather than silently ignored.

    A malformed field name does not error on Europe PMC — it can come back as an
    unfiltered result set. Trusting that would silently destroy the retrospective
    benchmark, whose entire premise is that literature after year X was excluded.
    So we compare bounded vs unbounded hit counts and require a strict reduction.
    """
    field = field or DATE_FIELD
    unbounded = count(probe, timeout=timeout)
    clause = _year_clause(year_min, None, field=field)
    bounded = count(f"({probe}) AND {clause}", timeout=timeout)
    return {
        "field": field, "clause": clause,
        "unbounded": unbounded, "bounded": bounded,
        "applied": bool(0 < bounded < unbounded),
    }


def search_best(hypothesis_statement: str, mechanism: str = "", *,
                max_results: int = 5, year_min: int | None = None,
                year_max: int | None = None, min_terms: int = 2, max_terms: int = 5,
                field: str = "", timeout: float = 30.0) -> tuple[List[Dict[str, str]], str]:
    """Screened, backed-off literature search. Returns (records, query_actually_used).

    Two failures this removes, both observed:

    1. A paper's own coinage (e.g. "PGViS") has zero records, so ANDing it with
       anything returns nothing — and "no literature" then reads as "novel". Every
       candidate term is screened with a one-hit count query first and dropped if the
       literature has never used it. The dropped terms are reported in the query
       string so the report says WHY a search was narrow.
    2. Even screened terms can be jointly too specific, so we back off
       max_terms -> min_terms, widening until something returns.

    Raises PubMedError on network failure. Returns ([], why) ONLY when the searches
    genuinely ran and genuinely matched nothing — the caller must be able to tell
    those apart.
    """
    yc = _year_clause(year_min, year_max, field=field)
    kept: List[str] = []
    dropped: List[str] = []
    for t in candidate_terms(hypothesis_statement, mechanism, max_terms=12)[:10]:
        if count(t, timeout=timeout) > 0:
            kept.append(t)
        else:
            dropped.append(t)
        if len(kept) >= max_terms:
            break

    note = f" (dropped, absent from literature: {', '.join(dropped)})" if dropped else ""
    if not kept:
        return [], f"no searchable term{note}"

    # `lo` must never exceed the number of terms we actually kept, or the range is empty
    # and NOTHING is searched — a single surviving term would silently return no records
    # and read as "nothing published". Caught by the one-surviving-term case in the tests.
    hi = min(len(kept), max_terms)
    lo = min(max(min_terms, 1), hi)
    for k in range(hi, lo - 1, -1):
        q = _compose(kept[:k], yc)
        recs = search(q, max_results=max_results, timeout=timeout)
        if recs:
            return recs, q + note
    return [], _compose(kept[:lo], yc) + note


if __name__ == "__main__":                      # settle date bounding by measurement
    import sys
    print(f"Europe PMC date-bounding check  ({EUROPE_PMC})\n")
    ok = False
    for f in ("FIRST_PDATE", "PUB_YEAR"):
        try:
            r = verify_date_bounding(field=f)
            verdict = "APPLIED" if r["applied"] else "IGNORED — DO NOT USE"
            print(f"  {f:<12} {r['clause']:<40} "
                  f"{r['unbounded']:>12,} -> {r['bounded']:>12,}  {verdict}")
            ok = ok or r["applied"]
        except PubMedError as e:
            print(f"  {f:<12} ERROR: {e}")
    print(f"\nDATE_FIELD is currently {DATE_FIELD!r}.")
    sys.exit(0 if ok else 1)
