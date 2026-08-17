from __future__ import annotations

import math
import re
from typing import Dict, List


try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None


def toks(s: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", s.lower())


def cosine(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(x * x for x in a[:n])) or 1.0
    nb = math.sqrt(sum(x * x for x in b[:n])) or 1.0
    return dot / (na * nb)


class HybridRetriever:
    def __init__(self, chunks: List[Dict[str, str]], llm=None):
        self.chunks = chunks
        self.docs_toks = [toks(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.docs_toks) if chunks and BM25Okapi else None
        self.llm = llm
        self.emb = None
        if llm and chunks:
            try:
                self.emb = llm.embed([c["text"][:2000] for c in chunks])
            except Exception:
                self.emb = None

    def search(self, query: str, k: int = 8) -> List[Dict[str, str]]:
        if not self.chunks:
            return []
        scores = [0.0] * len(self.chunks)
        if self.bm25:
            bm = self.bm25.get_scores(toks(query))
            max_bm = max(bm) if len(bm) else 1.0
            for i, s in enumerate(bm):
                scores[i] += 0.55 * (float(s) / (float(max_bm) or 1.0))
        else:
            q = set(toks(query))
            raw = [len(q.intersection(set(d))) / (len(q) or 1) for d in self.docs_toks]
            mx = max(raw) if raw else 1.0
            for i, s in enumerate(raw):
                scores[i] += 0.55 * (s / (mx or 1.0))
        if self.emb and self.llm:
            try:
                qv = self.llm.embed([query])[0]
                sims = [cosine(qv, v) for v in self.emb]
                mn, mx = min(sims), max(sims)
                denom = mx - mn or 1.0
                for i, s in enumerate(sims):
                    scores[i] += 0.45 * ((s - mn) / denom)
            except Exception:
                pass
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        out = []
        for i in order:
            item = dict(self.chunks[i])
            item["retrieval_score"] = round(scores[i], 4)
            out.append(item)
        return out
