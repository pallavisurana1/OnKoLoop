"""Focused offline checks for lexical/dense retrieval and fallback behavior."""
from __future__ import annotations

from .retrieval import HybridRetriever


class FakeEmbedder:
    model_name = "fake-biomedical-encoder"

    def encode_documents(self, texts):
        return [[1.0, 0.0] if "lung" in t.lower() else [0.0, 1.0] for t in texts]

    def encode_query(self, text):
        return [1.0, 0.0] if "pulmonary" in text.lower() else [0.0, 1.0]


class FailingEmbedder:
    model_name = "unavailable"

    def encode_documents(self, texts):
        raise RuntimeError("model not staged")


def main() -> int:
    chunks = [
        {"id": "a", "source": "a.txt", "text": "Lung adenocarcinoma cells express KRAS."},
        {"id": "b", "source": "b.txt", "text": "Colorectal tumor cells express APC."},
    ]

    dense = HybridRetriever(chunks, llm=None, embedding_backend=FakeEmbedder())
    result = dense.search("pulmonary cancer", k=1)[0]
    assert result["id"] == "a"
    assert result["retrieval_backend"] == "bm25+embedding"
    assert result["embedding_model"] == "fake-biomedical-encoder"
    assert set(result["retrieval_scores"]) == {"lexical", "dense", "fusion"}

    fallback = HybridRetriever(chunks, llm=None, embedding_backend=FailingEmbedder())
    result = fallback.search("KRAS", k=1)[0]
    assert result["id"] == "a"
    assert result["retrieval_backend"] == "bm25"

    print("ONKOLOOP_RETRIEVAL_TEST: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
