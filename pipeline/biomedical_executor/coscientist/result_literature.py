"""Europe PMC follow-up for completed, public-data analysis artifacts.

The query is derived from the saved result table and pathway summary, never from a raw matrix.
It is a literature-context layer: citations may contextualise a signal but never change the
statistical DE verdict or pathway FDR.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable


def _top_symbols(bundle: dict[str, Any], limit: int = 4) -> list[str]:
    outputs = bundle.get("outputs") or {}
    path = outputs.get("annotated DE results") or outputs.get("DESeq2 results")
    if not path or not Path(path).exists():
        return []
    try:
        import pandas as pd
        frame = pd.read_csv(path, sep="\t")
        symbol = next((c for c in frame.columns if str(c).lower() in {"gene_symbol", "symbol", "gene"}), None)
        if symbol is None: return []
        padj = next((c for c in frame.columns if str(c).lower() in {"padj", "fdr", "adj.p.val"}), None)
        if padj: frame = frame.sort_values(padj)
        return [str(x).upper() for x in frame[symbol].dropna().astype(str) if str(x).strip()][:limit]
    except Exception:
        return []


def contextualise(bundle: dict[str, Any], *, question: str, llm_fn: Callable[[str], str], limit: int = 6) -> dict[str, Any]:
    """Retrieve real Europe PMC records relevant to the most prominent completed result."""
    symbols = _top_symbols(bundle)
    pathway = bundle.get("pathway_analysis") or {}
    terms = []
    for direction in ("upregulated", "downregulated"):
        table = ((pathway.get("directions") or {}).get(direction) or {}).get("table")
        if table and Path(table).exists():
            try:
                import pandas as pd
                p = pd.read_csv(table, sep="\t")
                if not p.empty and "pathway" in p: terms.append(str(p.iloc[0]["pathway"]))
            except Exception: pass
    if not symbols and not terms:
        return {"status": "unavailable", "reason": "no completed DE symbols or pathways available for literature context"}
    # The LLM controls concise scientific wording; strict artifact fields bound the query topic.
    prompt = ("Return ONLY a short Europe PMC query (maximum 10 tokens) for literature that can "
              "contextualise—not validate—a public cohort result. Include at most two symbols or one pathway.\n"
              f"Question: {question[:300]}\nTop symbols: {', '.join(symbols)}\nTop pathways: {'; '.join(terms[:2])}")
    try:
        query = " ".join((llm_fn(prompt) or "").replace('"', '').split())[:180]
    except Exception:
        query = " ".join(symbols[:2] + terms[:1])
    if not query: query = " ".join(symbols[:2] + terms[:1])
    from . import literature
    records = literature.search(query, limit=limit)
    return {"status": "available" if records else "no_records", "query": query,
            "derived_from": {"top_symbols": symbols, "top_pathways": terms[:2]},
            "note": "Europe PMC records provide external context only; they do not modify computed statistics or verdict.",
            "records": [r.to_dict() for r in records]}


def write(context: dict[str, Any], out_dir: Path) -> Path:
    path = out_dir / "result_literature_context.json"
    path.write_text(json.dumps(context, indent=2))
    return path
