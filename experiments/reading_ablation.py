#!/usr/bin/env python3
"""Offline descriptive chunking ablation on a paper and optional supplement."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from onko_loop.llm import MockLLM
from onko_loop.loaders import chunk_text, read_paper_pages
from onko_loop.retrieval import HybridRetriever


_STOP = {
    "about", "after", "also", "among", "been", "between", "both", "could", "each",
    "from", "have", "into", "more", "most", "other", "over", "same", "such", "than",
    "that", "their", "there", "these", "this", "those", "through", "under", "using",
    "were", "which", "while", "with", "within", "would",
}


def _anchor(text: str) -> str:
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", text)
    selected = []
    seen = set()
    for word in words:
        key = word.lower()
        if key in _STOP or key in seen:
            continue
        seen.add(key)
        selected.append(word)
        if len(selected) == 18:
            break
    return " ".join(selected)


def _run_strategy(documents: list[dict[str, Any]], strategy: str, top_k: int) -> dict[str, Any]:
    chunks = []
    for document in documents:
        chunks.extend(chunk_text(
            document["text"], chunk_words=320, overlap_words=60,
            source=document["source"], document_type=document["document_type"],
            pages=document["pages"], strategy=strategy,
        ))
    retriever = HybridRetriever(chunks, MockLLM())
    anchors = []
    for chunk in chunks:
        query = _anchor(str(chunk["text"])[:1200])
        if query:
            anchors.append((query, chunk))
    # Cap the deterministic diagnostic so a large supplement stays quick.
    stride = max(1, len(anchors) // 200)
    anchors = anchors[::stride][:200]
    recovered = {k: {"source": 0, "page": 0} for k in (1, 3, top_k)}
    for query, expected in anchors:
        retrieved = retriever.search(query, k=top_k)
        for k in recovered:
            selected = retrieved[:k]
            if any(row.get("source") == expected.get("source") for row in selected):
                recovered[k]["source"] += 1
            page = expected.get("page_start")
            if page is not None and any(
                row.get("source") == expected.get("source")
                and row.get("page_start") is not None
                and row.get("page_start") <= page <= row.get("page_end")
                for row in selected
            ):
                recovered[k]["page"] += 1
    total = max(1, len(chunks))
    return {
        "strategy": strategy,
        "chunk_count": len(chunks),
        "chunks_crossing_section_boundaries": sum(bool(c.get("crosses_sections")) for c in chunks),
        "section_label_coverage": sum(bool(c.get("section")) for c in chunks) / total,
        "anchor_queries": len(anchors),
        "anchor_retrieval_hits": recovered,
        "interpretation": (
            "Self-retrieval diagnostic only: anchors are sampled from the same source chunks. "
            "This is not a relevance benchmark or evidence of improved scientific accuracy."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", required=True, help="Main paper PDF/TXT/MD")
    parser.add_argument("--supplement", action="append", default=[],
                        help="Supplementary PDF/TXT/MD; repeat for multiple files")
    parser.add_argument("--out", required=True, help="JSON output path")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    sources = [(args.paper, "paper")] + [(path, "supplement") for path in args.supplement]
    documents = []
    for source, document_type in sources:
        pages = read_paper_pages(source)
        documents.append({
            "source": Path(source).name,
            "document_type": document_type,
            "pages": pages,
            "text": "\n\n".join(str(page["text"]) for page in pages),
        })
    results = {
        "inputs": [{"source": d["source"], "document_type": d["document_type"],
                    "pages": len(d["pages"]),
                    "characters": len(d["text"])} for d in documents],
        "strategies": [_run_strategy(documents, strategy, max(1, args.top_k))
                       for strategy in ("fixed", "section")],
        "note": (
            "No supplement was supplied." if not args.supplement
            else "Supplement supplied and treated as a linked evidence document."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
