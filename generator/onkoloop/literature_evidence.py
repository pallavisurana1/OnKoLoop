"""Claim-level literature evidence for OnKoLoop: GXL Paperclip first, Semantic Scholar as fallback.

Put at generator/onkoloop/literature_evidence.py (next to paperclip_client.py and s2_client.py).

    from onkoloop.literature_evidence import check_claim
    r = check_claim("Epacadostat increases CD8+ T-cell infiltration in ovarian cancer")
    r["assessment"]  # supports | refutes | mixed | insufficient | related_only | unavailable
    r["provider"]    # paperclip | semantic_scholar | none
    r["passages"]    # [{stance, quote, title, year, pmid, doi, study_design, confidence, ...}]

Order:
1. GXL Paperclip Evidence API (`paperclip evidence --json`): passages judged SUPPORTS / REFUTES with
   confidence, study design and retraction status. Gives a real verdict.
2. Semantic Scholar snippet search, used only if Paperclip is unavailable (CLI missing, auth,
   network, quota). It returns matching passages but does not judge them, so the assessment is
   "related_only", never supports/refutes; report it as context, not as confirmation.
Set LIT_EVIDENCE_PROVIDERS=paperclip,semantic_scholar (default) to change or restrict the order;
use the same setting for every model in a comparison.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

_PC = None
_S2 = None


def _paperclip():
    global _PC
    if _PC is None:
        from .paperclip_client import PaperclipClient
        _PC = PaperclipClient()
    return _PC


def _s2():
    global _S2
    if _S2 is None:
        from .s2_client import S2Client
        _S2 = S2Client()
    return _S2


def _from_s2(claim: str, n: int) -> Dict[str, Any]:
    s2 = _s2()
    snippets = s2.search_snippets(claim, limit=n)
    if not snippets:
        return {"assessment": "unavailable", "passages": [], "error": s2.last_error or "no snippets"}
    passages = []
    for sn in snippets:
        paper = sn.get("paper") or {}
        ext = paper.get("externalIds") or {}
        passages.append({"stance": "unjudged", "quote": sn.get("text", ""), "confidence": sn.get("score"),
                         "section": sn.get("section"), "study_design": None,
                         "title": paper.get("title", ""), "year": paper.get("year"),
                         "pmid": ext.get("PubMed") or ext.get("PMID"), "doi": ext.get("DOI"),
                         "url": paper.get("url"), "retracted": False, "source": "semantic-scholar-snippet"})
    return {"assessment": "related_only", "passages": passages, "error": None}


def check_claim(claim: str, *, n: int = 5, deep: bool = False,
                providers: Optional[List[str]] = None) -> Dict[str, Any]:
    order = providers or [p.strip() for p in os.getenv("LIT_EVIDENCE_PROVIDERS", "paperclip,semantic_scholar").split(",") if p.strip()]
    tried: Dict[str, str] = {}
    for name in order:
        try:
            if name == "paperclip":
                res = _paperclip().check_claim(claim, n=n, deep=deep)
            elif name in {"semantic_scholar", "s2"}:
                res = _from_s2(claim, n)
                name = "semantic_scholar"
            else:
                tried[name] = "unknown provider"; continue
        except Exception as exc:  # never break a hypothesis run
            tried[name] = f"{type(exc).__name__}: {exc}"; continue
        if res.get("assessment") not in (None, "unavailable"):
            return {**res, "claim": claim, "provider": name, "fallbacks_tried": tried}
        tried[name] = res.get("error") or "unavailable"
    return {"claim": claim, "assessment": "unavailable", "passages": [], "provider": "none",
            "fallbacks_tried": tried, "error": "; ".join(f"{k}: {v}" for k, v in tried.items())}


def main() -> int:
    import sys
    claim = " ".join(sys.argv[1:]) or "Epacadostat increases CD8+ T-cell infiltration in ovarian cancer"
    r = check_claim(claim)
    print(f"provider: {r['provider']}   assessment: {r['assessment']}   fallbacks tried: {r.get('fallbacks_tried')}")
    for p in r["passages"][:8]:
        print(f"  {p['stance']:9s} {str(p.get('study_design') or ''):14s} {str(p.get('title'))[:70]} (pmid={p.get('pmid')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
