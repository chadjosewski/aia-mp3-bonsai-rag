"""Three retrieval methods over one chunking configuration: BM25, vector and hybrid.

Hybrid scores every chunk with both methods, min-max normalises each score vector to 0-1 over the
whole corpus, and combines them as alpha * vector + (1 - alpha) * bm25. Without that normalisation
unbounded BM25 scores swamp cosine similarities, the failure the brief warns about.
"""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from .schemas import Chunk
from .vectorstore import FaissStore

_TOKEN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in into is it its of on or so "
    "that the their then there these this to was what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype="float32")
    return ((x - lo) / (hi - lo)).astype("float32")


class BM25Retriever:
    kind = "bm25"

    def __init__(self, chunks: list[Chunk]):
        self.ids = [c.id for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c.text) or ["_empty_"] for c in chunks])

    @property
    def name(self) -> str:
        return "bm25"

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype="float32")

    def search(self, query: str, k: int, query_vector: np.ndarray | None = None) -> list[tuple[str, float]]:
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [(self.ids[i], float(s[i])) for i in top]


class VectorRetriever:
    kind = "vector"

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, model: str):
        self.ids = [c.id for c in chunks]
        self.model = model
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.store = FaissStore(self.vectors.shape[1])
        self.store.add(self.ids, self.vectors)
        self._pos = {cid: i for i, cid in enumerate(self.ids)}

    @property
    def name(self) -> str:
        return f"vector_{self.model}"

    def scores(self, query_vector: np.ndarray) -> np.ndarray:
        return self.vectors @ np.asarray(query_vector, dtype="float32").ravel()

    def search(self, query: str, k: int, query_vector: np.ndarray | None = None) -> list[tuple[str, float]]:
        if query_vector is None:
            raise ValueError("vector retrieval needs the query's embedding")
        return self.store.search(query_vector, k)[0]


class HybridRetriever:
    kind = "hybrid"

    def __init__(self, bm25: BM25Retriever, vector: VectorRetriever, alpha: float = 0.7):
        if bm25.ids != vector.ids:
            raise ValueError("BM25 and vector indexes must hold the same chunks in the same order")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.bm25, self.vector, self.alpha = bm25, vector, alpha
        self.ids = bm25.ids

    @property
    def name(self) -> str:
        return f"hybrid_{self.vector.model}_alpha{self.alpha:g}"

    def combined(self, query: str, query_vector: np.ndarray) -> np.ndarray:
        v = minmax(self.vector.scores(query_vector))
        b = minmax(self.bm25.scores(query))
        return self.alpha * v + (1.0 - self.alpha) * b

    def search(self, query: str, k: int, query_vector: np.ndarray | None = None) -> list[tuple[str, float]]:
        if query_vector is None:
            raise ValueError("hybrid retrieval needs the query's embedding")
        s = self.combined(query, query_vector)
        top = np.argsort(-s, kind="stable")[:k]
        return [(self.ids[i], float(s[i])) for i in top]
