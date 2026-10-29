"""Optional Paperclip Evidence API client for claim-level literature retrieval."""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List
from urllib.parse import urlparse

import requests

from .pubmed import HOST as EUROPE_PMC_HOST, PubMedError

DEFAULT_BASE_URL = "https://paperclip.gxl.ai/api/v1"


class EvidenceAPIError(RuntimeError):
    pass


def api_host(config: Dict[str, Any]) -> str:
    base_url = str(config.get("base_url", DEFAULT_BASE_URL)).strip().rstrip("/")
    parsed = urlparse(base_url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise EvidenceAPIError("Evidence API base_url must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise EvidenceAPIError("Evidence API base_url must not contain credentials, query, or fragment")
    if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise EvidenceAPIError("Evidence API must use HTTPS except for localhost")
    if parsed.path.rstrip("/") not in {"", "/api/v1"}:
        raise EvidenceAPIError("Evidence API base_url must point to its /api/v1 root")
    return parsed.hostname


def configured_network_hosts(config: Dict[str, Any]) -> set[str]:
    """Return only literature hosts explicitly enabled in the OnKoLoop config."""
    hosts = set()
    if (config.get("pubmed") or {}).get("enabled"):
        hosts.add(EUROPE_PMC_HOST)
    if (config.get("evidence_api") or {}).get("enabled"):
        hosts.update({api_host(config["evidence_api"]), EUROPE_PMC_HOST})
    return hosts


def _citation_url(paper: Dict[str, Any]) -> str:
    pmid = str(paper.get("pmid") or "").strip()
    doi = str(paper.get("doi") or "").strip()
    if pmid:
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if doi:
        return f"https://doi.org/{doi}"
    return ""


def _normalise_items(
    items: Any,
    side: str,
    verify: Callable[[List[Dict[str, str]]], Dict[str, Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    if items is None and side == "neutral":
        return []
    if not isinstance(items, list):
        raise EvidenceAPIError(f"Evidence API returned a malformed {side} list")
    candidates = []
    for item in items:
        if not isinstance(item, dict):
            raise EvidenceAPIError(f"Evidence API returned a malformed {side} item")
        paper = item.get("paper") if isinstance(item.get("paper"), dict) else {}
        pmid = str(paper.get("pmid") or "").strip()
        doi = str(paper.get("doi") or "").strip()
        candidates.append({
            "side": side,
            "evidence": str(item.get("evidence") or "")[:4000],
            "confidence": item.get("confidence"),
            "weight": item.get("weight"),
            "section": item.get("section"),
            "paper": {
                key: paper.get(key) for key in (
                    "id", "source", "title", "journal", "authors", "doi", "pmid",
                    "date", "year", "citations", "design", "retracted",
                    "expression_of_concern", "retraction_doi", "retraction_notice",
                )
            },
            "citation_url": _citation_url(paper),
            "europe_pmc_status": "uncheckable" if not (pmid or doi) else "pending",
        })

    identifiers = [
        {"pmid": str(row["paper"].get("pmid") or ""),
         "doi": str(row["paper"].get("doi") or "")}
        for row in candidates
        if row["paper"].get("pmid") or row["paper"].get("doi")
    ]
    try:
        verified = verify(identifiers) if identifiers else {}
    except PubMedError as e:
        for row in candidates:
            if row["europe_pmc_status"] == "pending":
                row["europe_pmc_status"] = "unavailable"
                row["europe_pmc_error"] = f"{type(e).__name__}: {e}"[:300]
        return candidates

    for row in candidates:
        if row["europe_pmc_status"] != "pending":
            continue
        pmid = str(row["paper"].get("pmid") or "")
        doi = str(row["paper"].get("doi") or "")
        pmid_match = verified.get(f"pmid:{pmid}") if pmid else None
        doi_match = verified.get(f"doi:{doi.lower()}") if doi else None
        confirmation = pmid_match or doi_match
        identifiers_match = (
            (not pmid or pmid_match is not None)
            and (not doi or doi_match is not None)
            and (pmid_match is None or doi_match is None or pmid_match == doi_match)
        )
        if confirmation and identifiers_match:
            row["europe_pmc_status"] = "verified"
            row["europe_pmc_title"] = confirmation.get("title")
            row["europe_pmc_year"] = confirmation.get("year")
            row["europe_pmc_retracted"] = confirmation.get("retracted")
        else:
            row["europe_pmc_status"] = "not_found"
    return candidates


def search_claim(
    claim: str,
    config: Dict[str, Any],
    *,
    verify: Callable[[List[Dict[str, str]]], Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Retrieve cited passages for one source-paper claim.

    Only the claim text is transmitted. Data summaries, excerpts, and cohort values are
    intentionally excluded from the request.
    """
    claim = " ".join(str(claim).split())
    if not 3 <= len(claim) <= 590:
        raise EvidenceAPIError("Evidence API claim must contain 3 to 590 characters")
    key_env = str(config.get("api_key_env", "PAPERCLIP_API_KEY"))
    api_key = os.getenv(key_env, "").strip()
    if not api_key:
        raise EvidenceAPIError(f"Evidence API key is missing; set {key_env}")
    base_url = str(config.get("base_url", DEFAULT_BASE_URL)).strip().rstrip("/")
    api_host(config)
    limit = max(1, min(int(config.get("limit", 3)), 10))
    min_conf = max(0.5, min(float(config.get("min_conf", 0.75)), 0.99))
    timeout = max(1, min(int(config.get("timeout_seconds", 90)), 300))
    try:
        response = requests.post(
            f"{base_url}/claims/support",
            headers={"X-API-Key": api_key, "Content-Type": "application/json"},
            json={
                "claim": claim,
                "limit": limit,
                "min_conf": min_conf,
                "include_neutral": True,
                "include_context": False,
            },
            timeout=timeout,
            allow_redirects=False,
        )
    except requests.RequestException as e:
        raise EvidenceAPIError(f"Evidence API request failed: {type(e).__name__}") from e
    if not 200 <= response.status_code < 300:
        raise EvidenceAPIError(f"Evidence API returned HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as e:
        raise EvidenceAPIError("Evidence API returned invalid JSON") from e
    if not isinstance(payload, dict) or not isinstance(payload.get("counts"), dict):
        raise EvidenceAPIError("Evidence API response is missing its counts object")

    return {
        "status": "available",
        "request_id": payload.get("id"),
        "model_version": payload.get("model_version"),
        "claim": str(payload.get("claim") or claim),
        "counts": payload["counts"],
        "supports": _normalise_items(payload.get("supports", []), "supports", verify),
        "refutes": _normalise_items(payload.get("refutes", []), "refutes", verify),
        "neutral": _normalise_items(payload.get("neutral", []), "neutral", verify),
        "note": "Retrieved passages are candidate evidence, not truth labels. "
                "Verify source relevance and study scope before citing.",
    }
