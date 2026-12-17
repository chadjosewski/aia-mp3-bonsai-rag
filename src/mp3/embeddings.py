"""Batch embeddings with the OpenAI embedding API, run in parallel and cached on disk.

The cache is keyed by model and text hash, so re-running the grid or changing evaluation code never
re-embeds. Vectors are L2-normalised, so inner product equals cosine similarity.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype="float32")
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


class OpenAIEmbedder:
    """text-embedding-3-small / -large through the OpenAI API (or a compatible base_url)."""

    def __init__(self, model: str, api_key: str, base_url: str | None = None, batch_size: int = 128,
                 workers: int = 4, max_retries: int = 5, timeout_s: float = 60.0):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0)
        self.batch_size, self.workers, self.max_retries = batch_size, workers, max_retries
        self.usage_tokens = 0

    def _call(self, batch: list[str]) -> list[list[float]]:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.embeddings.create(model=self.model, input=batch)
                self.usage_tokens += getattr(resp.usage, "total_tokens", 0) or 0
                return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError):
                if attempt == self.max_retries:
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError("unreachable")

    def embed(self, texts: list[str]) -> np.ndarray:
        batches = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = list(pool.map(self._call, batches))
        return _normalise(np.array([v for r in results for v in r], dtype="float32"))


class HashEmbedder:
    """Offline stand-in for tests: a deterministic bag-of-words hashing embedder."""

    def __init__(self, dim: int = 256, model: str = "hash-bow-256"):
        self.dim, self.model = dim, model

    def embed(self, texts: list[str]) -> np.ndarray:
        import re

        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        return _normalise(out)


def _key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()


class EmbeddingCache:
    """One .npy matrix plus a key index per model under cache_dir/embeddings/<model>/."""

    def __init__(self, cache_dir: Path):
        self.root = Path(cache_dir) / "embeddings"

    def _paths(self, model: str) -> tuple[Path, Path]:
        d = self.root / model.replace("/", "_")
        return d / "vectors.npy", d / "keys.json"

    def _load(self, model: str) -> tuple[dict[str, int], np.ndarray | None]:
        vp, kp = self._paths(model)
        if not kp.exists():
            return {}, None
        return json.loads(kp.read_text(encoding="utf-8")), np.load(vp)

    def embed(self, embedder: Embedder, texts: list[str]) -> tuple[np.ndarray, int]:
        """Return vectors for texts (cached ones reused) and how many were newly embedded."""
        index, mat = self._load(embedder.model)
        keys = [_key(embedder.model, t) for t in texts]
        missing = list(dict.fromkeys(k for k in keys if k not in index))
        if missing:
            by_key = {k: t for k, t in zip(keys, texts)}
            new = embedder.embed([by_key[k] for k in missing])
            start = 0 if mat is None else mat.shape[0]
            mat = new if mat is None else np.vstack([mat, new])
            for j, k in enumerate(missing):
                index[k] = start + j
            vp, kp = self._paths(embedder.model)
            vp.parent.mkdir(parents=True, exist_ok=True)
            np.save(vp, mat)
            kp.write_text(json.dumps(index), encoding="utf-8")
        return mat[[index[k] for k in keys]], len(missing)
