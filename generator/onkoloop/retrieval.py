from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional, Sequence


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


class SentenceTransformerEmbedder:
    """Optional local biomedical encoder.

    The encoder is deliberately opt-in: importing OnKoLoop never downloads model
    weights. For MedCPT, pass separate query and document encoder names because
    the two checkpoints are trained for different sides of retrieval.
    """

    def __init__(
        self,
        model_name: str,
        query_model_name: Optional[str] = None,
        device: Optional[str] = None,
        cache_folder: Optional[str] = None,
        batch_size: int = 32,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for a local dense encoder; "
                "install `pip install -e '.[retrieval]'`"
            ) from exc
        kwargs: Dict[str, Any] = {}
        if device:
            kwargs["device"] = device
        if cache_folder:
            kwargs["cache_folder"] = cache_folder
        self.model_name = model_name
        self.query_model_name = query_model_name or model_name
        self.batch_size = batch_size
        self.doc_encoder = SentenceTransformer(model_name, **kwargs)
        self.query_encoder = (
            self.doc_encoder
            if self.query_model_name == model_name
            else SentenceTransformer(self.query_model_name, **kwargs)
        )

    def encode_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return self.doc_encoder.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True
        ).tolist()

    def encode_query(self, text: str) -> List[float]:
        return self.query_encoder.encode(
            [text], batch_size=1, normalize_embeddings=True
        )[0].tolist()

    @classmethod
    def from_config(cls, retrieval_cfg: Dict[str, Any]) -> Optional["SentenceTransformerEmbedder"]:
        model = str(retrieval_cfg.get("embedding_model") or os.getenv("ONKOLOOP_EMBEDDING_MODEL", "")).strip()
        if not model:
            return None
        return cls(
            model_name=model,
            query_model_name=str(
                retrieval_cfg.get("embedding_query_model")
                or os.getenv("ONKOLOOP_EMBEDDING_QUERY_MODEL", "")
                or model
            ),
            device=str(retrieval_cfg.get("embedding_device") or os.getenv("ONKOLOOP_EMBEDDING_DEVICE", "")).strip() or None,
            cache_folder=str(
                retrieval_cfg.get("embedding_cache")
                or os.getenv("SENTENCE_TRANSFORMERS_HOME", "")
            ).strip() or None,
            batch_size=int(retrieval_cfg.get("embedding_batch_size", 32)),
        )


class HybridRetriever:
    def __init__(
        self,
        chunks: List[Dict[str, str]],
        llm=None,
        embedding_backend: Optional[Any] = None,
        fusion: str = "rrf",
        rrf_k: int = 60,
    ):
        self.chunks = chunks
        self.docs_toks = [toks(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.docs_toks) if chunks and BM25Okapi else None
        self.llm = llm
        self.embedding_backend = embedding_backend
        self.fusion = fusion
        self.rrf_k = rrf_k
        self.emb = None
        self.embedding_model = getattr(embedding_backend, "model_name", None)
        if embedding_backend and chunks:
            try:
                self.emb = embedding_backend.encode_documents([c["text"][:2000] for c in chunks])
            except Exception:
                self.emb = None
        elif llm and chunks:
            try:
                self.emb = llm.embed([c["text"][:2000] for c in chunks])
            except Exception:
                self.emb = None

    def search(self, query: str, k: int = 8) -> List[Dict[str, str]]:
        if not self.chunks:
            return []
        lexical = [0.0] * len(self.chunks)
        if self.bm25:
            bm = self.bm25.get_scores(toks(query))
            max_bm = max(bm) if len(bm) else 1.0
            for i, s in enumerate(bm):
                lexical[i] = float(s) / (float(max_bm) or 1.0)
        else:
            q = set(toks(query))
            raw = [len(q.intersection(set(d))) / (len(q) or 1) for d in self.docs_toks]
            mx = max(raw) if raw else 1.0
            for i, s in enumerate(raw):
                lexical[i] = s / (mx or 1.0)
        dense = [0.0] * len(self.chunks)
        if self.emb and (self.embedding_backend or self.llm):
            try:
                qv = (
                    self.embedding_backend.encode_query(query)
                    if self.embedding_backend
                    else self.llm.embed([query])[0]
                )
                sims = [cosine(qv, v) for v in self.emb]
                mn, mx = min(sims), max(sims)
                denom = mx - mn or 1.0
                for i, s in enumerate(sims):
                    dense[i] = (s - mn) / denom
            except Exception:
                pass
        scores = [0.0] * len(self.chunks)
        if self.fusion == "weighted":
            scores = [0.55 * lexical[i] + 0.45 * dense[i] for i in range(len(self.chunks))]
        else:
            lexical_order = sorted(range(len(scores)), key=lambda i: lexical[i], reverse=True)
            dense_order = sorted(range(len(scores)), key=lambda i: dense[i], reverse=True)
            for rank, i in enumerate(lexical_order):
                scores[i] += 1.0 / (self.rrf_k + rank + 1)
            if any(dense):
                for rank, i in enumerate(dense_order):
                    scores[i] += 1.0 / (self.rrf_k + rank + 1)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        out = []
        for i in order:
            item = dict(self.chunks[i])
            item["retrieval_score"] = round(scores[i], 4)
            item["retrieval_scores"] = {
                "lexical": round(lexical[i], 4),
                "dense": round(dense[i], 4),
                "fusion": self.fusion,
            }
            item["retrieval_backend"] = "bm25+embedding" if any(dense) else "bm25"
            if self.embedding_model:
                item["embedding_model"] = self.embedding_model
            out.append(item)
        return out
