"""Optional local biomedical context for paper-grounded hypothesis generation.

This bridge is deliberately advisory. OptimusKG, Harmonizome, and the Biomni lake
describe available biology/data; they are marked as priors and never become statistical
evidence or an automatic hypothesis verdict.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List


_SYMBOL_RE = re.compile(r"\b[A-Z][A-Z0-9-]{1,9}\b")
_COMMON = {
    "THE", "AND", "FOR", "WITH", "FROM", "THIS", "THAT", "NOT", "WAS", "ARE",
    "PATIENTS", "CANCER", "MODEL", "PAPER", "DNA", "RNA", "USA", "OR", "CI",
}


def _candidate_entities(claims: Iterable[Any]) -> List[str]:
    found: List[str] = []
    for claim in claims:
        entities = getattr(claim, "entities", None)
        if isinstance(claim, dict):
            entities = claim.get("entities")
        for value in entities or []:
            token = str(value).strip()
            if token and token.upper() not in _COMMON:
                found.append(token)
        text = getattr(claim, "claim", "") if not isinstance(claim, dict) else claim.get("claim", "")
        for token in _SYMBOL_RE.findall(str(text)):
            if token not in _COMMON:
                found.append(token)
    return list(dict.fromkeys(found))[:30]


def _load_optional_backends():
    try:
        from biomedical_executor.coscientist.bioknowledge import load_kb
        from biomedical_executor.coscientist.harmonizome import HarmonizomeStore
        from biomedical_executor.coscientist.lake import LakeCache
        return load_kb(), HarmonizomeStore(), LakeCache()
    except Exception as exc:
        return None, None, None, f"{type(exc).__name__}: {exc}"


def build_context(claims: Iterable[Any], *, max_chars: int = 9000, allow_online: bool = False) -> Dict[str, Any]:
    """Query available local stores and return prompt text plus provenance."""
    entities = _candidate_entities(claims)
    loaded = _load_optional_backends()
    if len(loaded) == 4:
        kb, harmonizome, lake, import_error = loaded
    else:
        kb, harmonizome, lake = loaded
        import_error = ""
    result: Dict[str, Any] = {
        "entities": entities,
        "available": {
            "optimuskg": bool(kb and kb.available()),
            "harmonizome": bool(harmonizome and harmonizome.available()),
            "biomni_lake": bool(lake and lake.available()),
        },
        "optimuskg": [],
        "harmonizome": [],
        "biomni_lake": [],
        "warnings": [],
    }
    if import_error:
        result["warnings"].append(
            "Local knowledge backends unavailable; set PYTHONPATH to include pipeline: "
            + import_error
        )
    if kb and kb.available():
        for entity in entities[:12]:
            try:
                node = kb.describe(entity)
                neighbors = [edge.render() for edge in kb.neighbors(entity, limit=6)]
                if node or neighbors:
                    result["optimuskg"].append({
                        "entity": entity,
                        "node": node,
                        "neighbors": neighbors,
                    })
            except Exception as exc:
                result["warnings"].append(f"OptimusKG query failed for {entity}: {type(exc).__name__}")
    if harmonizome and harmonizome.available():
        try:
            result["harmonizome"] = harmonizome.query_genes(
                entities[:12], limit_per_gene=4,
                concepts=" ".join(entities),
            )
        except Exception as exc:
            result["warnings"].append(f"Harmonizome query failed: {type(exc).__name__}")
    if harmonizome and allow_online and not result["harmonizome"]:
        try:
            # The store's own environment switch remains an explicit per-service override.
            from biomedical_executor.coscientist.harmonizome import online_fallback_enabled
            if online_fallback_enabled():
                result["harmonizome"] = harmonizome.query_genes_online(entities[:6], limit_per_gene=4)
                for error in getattr(harmonizome, "last_online_errors", []):
                    result["warnings"].append(f"Harmonizome API unavailable for {error['gene']}: {error['error']}")
        except Exception as exc:
            result["warnings"].append(f"Harmonizome API unavailable: {type(exc).__name__}: {exc}")
    if lake and lake.available():
        for entity in entities[:12]:
            try:
                hit = lake.lookup(entity)
                if hit:
                    result["biomni_lake"].append(hit.to_dict())
            except Exception as exc:
                result["warnings"].append(f"Biomni lake lookup failed for {entity}: {type(exc).__name__}")
    lines = [
        "LOCAL KNOWLEDGE CONTEXT [PRIOR — excluded from statistical verdict]",
        "Use this only to connect entities to possible mechanisms, datasets, and tests.",
    ]
    for key, label in (
        ("optimuskg", "OptimusKG"),
        ("harmonizome", "Harmonizome"),
        ("biomni_lake", "Biomni data lake"),
    ):
        rows = result[key]
        if rows:
            lines.append(f"{label}:")
            for row in rows[:20]:
                lines.append("  " + str(row))
    result["prompt"] = "\n".join(lines)[:max_chars] if len(lines) > 2 else ""
    return result
