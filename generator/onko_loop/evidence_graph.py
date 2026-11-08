"""Build an artifact graph connecting claims, hypotheses, evidence, and planned tests."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List


def build(source_claims: Iterable[Any], hypotheses: Iterable[Any]) -> Dict[str, List[Dict[str, Any]]]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    seen = set()
    def add(node_id: str, kind: str, label: str, **attrs):
        if node_id not in seen:
            nodes.append({"id": node_id, "type": kind, "label": label, **attrs}); seen.add(node_id)
    for c in source_claims:
        cid = getattr(c, "id", "")
        add(f"claim:{cid}", "source_claim", getattr(c, "claim", ""), scope=getattr(c, "scope", ""),
            status=getattr(c, "status", ""), literature_status=getattr(c, "literature_status", ""))
        for i, record in enumerate(getattr(c, "literature_records", []) or []):
            rid = f"literature:{cid}:{i}"; add(rid, "independent_literature", record.get("source", ""), url=record.get("url", ""))
            edges.append({"source": rid, "target": f"claim:{cid}", "relation": "context_for"})
        for i, record in enumerate(getattr(c, "related_records", []) or []):
            rid = f"related:{cid}:{i}"; add(rid, "related_literature", record.get("source", ""), url=record.get("url", ""))
            edges.append({"source": rid, "target": f"claim:{cid}", "relation": "related_context_for"})
    for h in hypotheses:
        hid = f"hypothesis:{getattr(h, 'id', '')}"
        add(hid, "comparison_card", getattr(h, "statement", ""), comparison_gate=(getattr(h, "comparison_validation", {}) or {}).get("passed"))
        for cid in getattr(h, "source_claim_ids", []) or []:
            edges.append({"source": hid, "target": f"claim:{cid}", "relation": "competes_with"})
        contract = getattr(h, "analysis_contract", {}) or {}
        if contract:
            aid = f"analysis:{getattr(h, 'id', '')}"; add(aid, "analysis_contract", contract.get("kind", ""), status=contract.get("status", ""))
            edges.append({"source": hid, "target": aid, "relation": "tested_by"})
        for i, ev in enumerate(getattr(h, "evidence", []) or []):
            eid = f"evidence:{getattr(h, 'id', '')}:{i}"; add(eid, getattr(ev, "axis", "paper_retrieval"), getattr(ev, "source", ""), url=getattr(ev, "url", ""))
            edges.append({"source": eid, "target": hid, "relation": str(getattr(ev, "label", "NEUTRAL")).lower()})
    return {"nodes": nodes, "edges": edges}
