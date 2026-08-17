"""Artifact-grounded follow-up skill recommender.

This is a separate agent after numerical analysis.  It sees only the completed artifact
manifest and the installed ClawBio catalog, never the count matrix.  It recommends a next
skill; it never executes a networked skill or creates a biological conclusion automatically.
"""
from __future__ import annotations

import importlib.resources
import json
from pathlib import Path
from typing import Any, Callable


def _catalog() -> list[dict[str, Any]]:
    try:
        path = importlib.resources.files("clawbio").joinpath("skills", "catalog.json")
        with importlib.resources.as_file(path) as real_path:
            data = json.loads(Path(real_path).read_text())
        return [x for x in data.get("skills", []) if isinstance(x, dict)
                and x.get("has_script") and x.get("has_skill_md")]
    except Exception:
        return []


def _candidates(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank installed skills from artifact vocabulary, not a workflow-specific tool list."""
    words = " ".join(map(str, (bundle.get("outputs") or {}).keys())).lower()
    words += " " + str(bundle.get("analysis_kind", "")).lower()
    scored = []
    for skill in _catalog():
        haystack = " ".join(map(str, [skill.get("name", ""), skill.get("description", ""),
                                        *(skill.get("tags") or []), *(skill.get("trigger_keywords") or [])])).lower()
        score = sum(token in haystack for token in set(words.replace("-", " ").split()) if len(token) > 3)
        if score:
            scored.append((score, {k: skill.get(k) for k in ("name", "description", "version", "status",
                                                               "maturity_tier", "demo_command", "dependencies",
                                                               "chaining_partners")}))
    return [item for _, item in sorted(scored, key=lambda x: (-x[0], str(x[1].get("name"))))[:12]]


def recommend(bundle: dict[str, Any], *, question: str, llm_fn: Callable[[str], str]) -> dict[str, Any]:
    candidates = _candidates(bundle)
    if not candidates:
        return {"status": "unavailable", "reason": "no installed executable ClawBio catalog was found"}
    artifact_view = {"analysis_kind": bundle.get("analysis_kind"), "produced_by": bundle.get("produced_by"),
                     "outputs": list((bundle.get("outputs") or {}).keys()),
                     "group_counts": bundle.get("group_counts"), "pathway_available": bool(bundle.get("pathway_analysis"))}
    prompt = f"""You are a follow-up planning agent. Recommend the most useful NEXT analysis step after a completed run.
You see artifact metadata only, never raw patient-level data. Do not claim results and do not execute anything.

USER QUESTION: {question[:600]}
COMPLETED ARTIFACTS: {json.dumps(artifact_view, sort_keys=True)}
INSTALLED EXECUTABLE SKILLS: {json.dumps(candidates, sort_keys=True)}

Return ONLY JSON: {{"recommendations":[{{"skill":"exact catalog name","goal":"one sentence", "required_inputs":["existing artifact labels"], "why_now":"one sentence", "network_access":"none|public_gene_symbols_only|external_data", "requires_user_confirmation":true}}]}}.
Choose at most three skills. Recommend only an exact skill from the catalog. Prefer existing local artifacts. A networked recommendation must be explicitly labelled and require confirmation."""
    try:
        raw = llm_fn(prompt) or "{}"
        start, end = raw.find("{"), raw.rfind("}")
        obj = json.loads(raw[start:end + 1]) if start >= 0 and end >= start else {}
        allowed = {str(x.get("name")) for x in candidates}
        recs = [r for r in (obj.get("recommendations") or []) if isinstance(r, dict)
                and str(r.get("skill")) in allowed][:3]
        for rec in recs:
            rec["requires_user_confirmation"] = True
        return {"status": "available", "artifact_view": artifact_view,
                "catalog_candidates": candidates, "recommendations": recs}
    except Exception as exc:
        return {"status": "unavailable", "reason": f"follow-up agent failed: {type(exc).__name__}: {exc}",
                "catalog_candidates": candidates}
