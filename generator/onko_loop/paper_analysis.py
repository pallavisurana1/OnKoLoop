"""Adapters for pre-extracted paper-analysis JSON artifacts.

The standalone PDF extractor is intentionally decoupled from OnKoLoop.  This module
accepts its JSON output without asking a second model to re-extract the same paper,
while retaining claim provenance and hypothesis seeds for paired-paper comparison.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .claim_ledger import SourceClaim


def _text_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if value else []


def load_paper_analysis(path: str, paper_index: int = 1) -> Dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(path)
    payload = json.loads(source.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Paper analysis must be a JSON object: {path}")
    if not isinstance(payload.get("claims"), list):
        raise ValueError(f"Paper analysis has no claims list: {path}")
    payload["_analysis_path"] = str(source)
    payload["_paper_index"] = paper_index
    return payload


def analysis_claims(payload: Dict[str, Any]) -> List[SourceClaim]:
    """Convert extractor claims to the native OnKoLoop source-claim contract."""
    prefix = f"P{payload.get('_paper_index', 1)}-"
    claims: List[SourceClaim] = []
    for index, row in enumerate(payload.get("claims", []), start=1):
        if not isinstance(row, dict):
            continue
        claim_id = str(row.get("id") or f"C{index}")
        if not re.fullmatch(r"P\d+-[^-]+", claim_id):
            claim_id = prefix + claim_id
        pages = []
        for page in row.get("source_pages", []) or []:
            try:
                pages.append(int(page))
            except (TypeError, ValueError):
                continue
        claims.append(SourceClaim(
            id=claim_id,
            claim=str(row.get("claim", "")).strip()[:1000],
            claim_type=str(row.get("claim_type", "association"))[:100],
            scope=str(row.get("scope", "not specified in source"))[:400],
            entities=_text_list(row.get("entities"))[:20],
            direction=str(row.get("direction", "not specified"))[:300],
            status=str(row.get("status", "interpretation"))[:100],
            excerpt=str(row.get("excerpt", "")).strip()[:1200],
            caveat=str(row.get("caveat", "")).strip()[:700],
            source_pages=pages[:20],
            source_section=str(row.get("source_section", "")).strip()[:160],
        ))
    return claims


def analysis_context(payloads: Sequence[Dict[str, Any]], max_chars: int = 30000) -> str:
    """Build compact model context from all claims and hypothesis seeds."""
    parts: List[str] = []
    for payload in payloads:
        index = payload.get("_paper_index", 1)
        paper = payload.get("paper", {}) or {}
        parts.append(
            f"## PAPER {index}: {paper.get('title', 'untitled')}\n"
            f"Source artifact: {payload.get('_analysis_path', '')}\n"
            f"Pages: {paper.get('page_count', 'unknown')}\n"
        )
        claim_rows = payload.get("claims", []) or []
        parts.append("### Extracted claims\n" + json.dumps(claim_rows, indent=2))
        seed_rows = payload.get("hypotheses", []) or []
        if seed_rows:
            parts.append(
                "### Existing hypothesis seeds (proposals, not validated conclusions)\n"
                + json.dumps(seed_rows, indent=2)
            )
    return "\n\n".join(parts)[:max_chars]


def seed_context(payloads: Iterable[Dict[str, Any]], max_chars: int = 16000) -> str:
    rows = []
    for payload in payloads:
        index = payload.get("_paper_index", 1)
        for row in payload.get("hypotheses", []) or []:
            if isinstance(row, dict):
                rows.append({"paper": index, **row})
    return json.dumps(rows, indent=2)[:max_chars]
