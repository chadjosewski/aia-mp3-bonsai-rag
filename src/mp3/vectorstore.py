"""FAISS vector store with create, read, update and delete by chunk id.

A flat inner-product index over L2-normalised vectors (exact cosine search; the corpus is a few
thousand chunks, well under the brief's 10K guideline for a flat index), wrapped in an IndexIDMap2
so vectors can be removed and replaced by id.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class FaissStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self._ids: dict[str, int] = {}  # chunk id -> int64 faiss id
        self._rev: dict[int, str] = {}
        self._next = 0

    def __len__(self) -> int:
        return self.index.ntotal

    # create
    def add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if vectors.shape != (len(chunk_ids), self.dim):
            raise ValueError(f"expected {(len(chunk_ids), self.dim)}, got {vectors.shape}")
        dup = [c for c in chunk_ids if c in self._ids]
        if dup:
            raise KeyError(f"already stored: {dup[:3]}")
        ids = np.arange(self._next, self._next + len(chunk_ids), dtype="int64")
        self._next += len(chunk_ids)
        for c, i in zip(chunk_ids, ids.tolist()):
            self._ids[c], self._rev[i] = i, c
        self.index.add_with_ids(vectors, ids)

    # read
    def get(self, chunk_id: str) -> np.ndarray:
        return self.index.reconstruct(self._ids[chunk_id])

    def search(self, query_vectors: np.ndarray, k: int) -> list[list[tuple[str, float]]]:
        q = np.ascontiguousarray(np.atleast_2d(query_vectors), dtype="float32")
        k = min(k, len(self))
        scores, ids = self.index.search(q, k)
        return [[(self._rev[int(i)], float(s)) for s, i in zip(row_s, row_i) if i != -1]
                for row_s, row_i in zip(scores, ids)]

    # update
    def update(self, chunk_id: str, vector: np.ndarray) -> None:
        self.delete([chunk_id])
        self.add([chunk_id], np.atleast_2d(vector))

    # delete
    def delete(self, chunk_ids: list[str]) -> int:
        ids = np.array([self._ids.pop(c) for c in chunk_ids if c in self._ids], dtype="int64")
        for i in ids.tolist():
            self._rev.pop(i, None)
        return int(self.index.remove_ids(ids)) if len(ids) else 0

    # persistence
    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "ids.json").write_text(json.dumps({"dim": self.dim, "next": self._next, "ids": self._ids}), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "FaissStore":
        meta = json.loads((Path(directory) / "ids.json").read_text(encoding="utf-8"))
        store = cls(meta["dim"])
        store.index = faiss.read_index(str(Path(directory) / "index.faiss"))
        store._ids = meta["ids"]
        store._rev = {v: k for k, v in store._ids.items()}
        store._next = meta["next"]
        return store
