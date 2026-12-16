"""Second-stage reranking of the first-stage top-N: an open-source cross-encoder or Cohere Rerank.

The brief asks for Cohere reranking and allows any open-source reranker in its place; the default
here is the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (Apache-2.0), which runs locally.
"""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        """candidates: (chunk_id, text) in first-stage order. Returns (chunk_id, score), best first."""
        ...


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.name = f"cross_encoder:{model}"
        self.model = CrossEncoder(model)

    def rerank(self, query, candidates):
        if not candidates:
            return []
        scores = self.model.predict([(query, text) for _, text in candidates])
        order = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))
        return [(candidates[i][0], float(scores[i])) for i in order]


class CohereReranker:
    def __init__(self, api_key: str, model: str = "rerank-v3.5"):
        import cohere

        self.name = f"cohere:{model}"
        self.client, self.model = cohere.ClientV2(api_key=api_key), model

    def rerank(self, query, candidates):
        if not candidates:
            return []
        resp = self.client.rerank(model=self.model, query=query, documents=[t for _, t in candidates])
        return [(candidates[r.index][0], float(r.relevance_score)) for r in resp.results]


class LexicalOverlapReranker:
    """Offline stand-in for tests: scores by shared words."""

    name = "lexical_overlap"

    def rerank(self, query, candidates):
        q = set(query.lower().split())
        scored = [(cid, len(q & set(text.lower().split())) / (1 + len(q))) for cid, text in candidates]
        return sorted(scored, key=lambda x: -x[1])
