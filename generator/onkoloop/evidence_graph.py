"""Build an artifact graph connecting claims, hypotheses, evidence, and planned tests."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List


def build(source_claims: Iterable[Any], hypotheses: Iterable[Any]) -> Dict[str, List[Dict[str, Any]]]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    seen = set()

    def add(node_id: str, kind: str, label: str, **attrs):
        if node_id not in seen:
            nodes.append({"id": node_id, "type": kind, "label": label, **attrs})
            seen.add(node_id)

    claims = list(source_claims)
    claim_ids = {str(getattr(claim, "id", "")) for claim in claims}
    sources: Dict[tuple[str, str], str] = {}
    for c in claims:
        cid = getattr(c, "id", "")
        add(f"claim:{cid}", "source_claim", getattr(c, "claim", ""),
            scope=getattr(c, "scope", ""), status=getattr(c, "status", ""),
            claim_type=getattr(c, "claim_type", ""), excerpt=getattr(c, "excerpt", ""),
            caveat=getattr(c, "caveat", ""),
            literature_status=getattr(c, "literature_status", ""))
        for i, record in enumerate(getattr(c, "literature_records", []) or []):
            rid = f"literature:{cid}:{i}"
            add(rid, "independent_literature", record.get("source", ""),
                url=record.get("url", ""), text=record.get("text", ""))
            edges.append({"source": rid, "target": f"claim:{cid}", "relation": "context_for"})
        for i, record in enumerate(getattr(c, "related_records", []) or []):
            rid = f"related:{cid}:{i}"; add(rid, "related_literature", record.get("source", ""), url=record.get("url", ""))
            edges.append({"source": rid, "target": f"claim:{cid}", "relation": "related_context_for"})
    for h_index, h in enumerate(hypotheses, 1):
        hid = f"hypothesis:{getattr(h, 'id', '')}"
        add(hid, "comparison_card", getattr(h, "statement", ""),
            agent=getattr(h, "agent", ""), domain=getattr(h, "domain", ""),
            source_claim_summary=getattr(h, "source_claim_summary", ""),
            alternative=getattr(h, "alternative", ""), mechanism=getattr(h, "mechanism", ""),
            shared_observation=getattr(h, "shared_observation", ""),
            null_confounder=getattr(h, "null_confounder", ""),
            discriminating_prediction=getattr(h, "discriminating_prediction", ""),
            decisive_test=getattr(h, "decisive_test", ""),
            known_vs_speculative=getattr(h, "known_vs_speculative", ""),
            comparison_gate=(getattr(h, "comparison_validation", {}) or {}).get("passed"))
        for cid in getattr(h, "source_claim_ids", []) or []:
            if str(cid) in claim_ids:
                edges.append({"source": f"claim:{cid}", "target": hid,
                              "relation": "frames_alternative"})
        decision_id = f"decision:{getattr(h, 'id', '')}"
        add(decision_id, "decision_summary", f"Decision structure for H{h_index}",
            alternative=getattr(h, "alternative", ""),
            shared_observation=getattr(h, "shared_observation", ""),
            null_confounder=getattr(h, "null_confounder", ""),
            discriminating_prediction=getattr(h, "discriminating_prediction", ""),
            decisive_test=getattr(h, "decisive_test", ""),
            known_vs_speculative=getattr(h, "known_vs_speculative", ""))
        edges.append({"source": hid, "target": decision_id, "relation": "structured_as"})
        contract = getattr(h, "analysis_contract", {}) or {}
        if contract:
            aid = f"analysis:{getattr(h, 'id', '')}"
            add(aid, "analysis_contract", contract.get("kind", ""),
                status=contract.get("status", ""), rationale=contract.get("rationale", ""))
            edges.append({"source": hid, "target": aid, "relation": "tested_by"})
        for i, ev in enumerate(getattr(h, "evidence", []) or []):
            source_kind = getattr(ev, "source_kind", "paper")
            source = getattr(ev, "source", "")
            source_key = (str(source_kind), str(source))
            if source_key not in sources:
                source_id = f"source:{source_kind}:{len(sources) + 1}"
                sources[source_key] = source_id
                add(source_id, "source_document", source,
                    source_kind=source_kind, url=getattr(ev, "url", ""))
            eid = f"evidence:{getattr(h, 'id', '')}:{i}"
            kind = {"paper": "paper_passage", "data": "data_passage",
                    "literature": "independent_literature"}.get(source_kind, "evidence_passage")
            add(eid, kind, source, text=getattr(ev, "text", ""),
                chunk_id=getattr(ev, "chunk_id", ""),
                evidence_label=getattr(ev, "label", "NEUTRAL"),
                score=getattr(ev, "score", 0.0),
                retrieval_score=getattr(ev, "retrieval_score", 0.0),
                score_basis=getattr(ev, "score_basis", ""),
                rationale=getattr(ev, "rationale", ""), axis=getattr(ev, "axis", ""),
                source_kind=source_kind, url=getattr(ev, "url", ""))
            edges.append({"source": sources[source_key], "target": eid,
                          "relation": "contains_passage"})
            edges.append({"source": eid, "target": hid,
                          "relation": str(getattr(ev, "label", "NEUTRAL")).lower()})
    return {"nodes": nodes, "edges": edges}
