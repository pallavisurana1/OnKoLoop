from __future__ import annotations

import os
import urllib.parse
from typing import Dict, List

import requests


def openalex_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Free concept/literature lookup. Uses only public metadata/abstract snippets."""
    params = {"search": query, "per_page": max(1, min(int(max_results), 25))}
    key = os.environ.get("OPENALEX_API_KEY")
    if key:
        params["api_key"] = key
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    try:
        r = requests.get(url, timeout=30)
    except requests.RequestException as exc:
        raise RuntimeError(f"OpenAlex lookup unavailable ({type(exc).__name__})") from None
    if r.status_code >= 400:
        raise RuntimeError(f"OpenAlex lookup unavailable (HTTP {r.status_code}); check network, API key, or quota")
    results = []
    for w in r.json().get("results", [])[:max_results]:
        abstract = inverted_index_to_text(w.get("abstract_inverted_index") or {})
        results.append({
            "title": w.get("title") or "",
            "year": str(w.get("publication_year") or ""),
            "doi": w.get("doi") or "",
            "url": w.get("id") or "",
            "text": abstract[:1400],
        })
    return results


def inverted_index_to_text(inv: Dict[str, List[int]]) -> str:
    if not inv:
        return ""
    pairs = []
    for word, positions in inv.items():
        for p in positions:
            pairs.append((p, word))
    return " ".join(w for _, w in sorted(pairs))
