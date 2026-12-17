import numpy as np
import pytest

from mp3.chunking import chunk_fixed
from mp3.embeddings import EmbeddingCache, HashEmbedder
from mp3.retrieval import BM25Retriever, HybridRetriever, VectorRetriever, minmax
from mp3.schemas import ChunkingConfig
from mp3.vectorstore import FaissStore


@pytest.fixture
def setup(doc):
    text, pages = doc
    chunks = chunk_fixed(text, pages, ChunkingConfig(chunker="fixed_size", chunk_size=128, overlap=20))
    emb = HashEmbedder()
    vecs = emb.embed([c.text for c in chunks])
    return chunks, emb, vecs


def test_minmax_range():
    x = np.array([2.1, 18.7, 5.0], dtype="float32")
    y = minmax(x)
    assert y.min() == 0 and y.max() == 1
    assert np.all(minmax(np.array([3.0, 3.0])) == 0)


def test_bm25_finds_keyword_chunk(setup):
    chunks, _, _ = setup
    bm25 = BM25Retriever(chunks)
    top = bm25.search("eastings northings survey", 1)[0][0]
    assert "northings" in next(c.text for c in chunks if c.id == top)


def test_vector_and_hybrid_rank_and_scale(setup):
    chunks, emb, vecs = setup
    bm25 = BM25Retriever(chunks)
    vec = VectorRetriever(chunks, vecs, emb.model)
    hyb = HybridRetriever(bm25, vec, alpha=0.7)
    q = "clash sets and BCF topics"
    qv = emb.embed([q])[0]
    for r in (vec, hyb):
        hits = r.search(q, 5, qv)
        assert len(hits) == min(5, len(chunks))
        scores = [s for _, s in hits]
        assert scores == sorted(scores, reverse=True)
    # hybrid scores are in [0, 1] because both inputs are normalised
    assert all(0.0 <= s <= 1.0 + 1e-6 for _, s in hyb.search(q, len(chunks), qv))
    assert "lash" in next(c.text for c in chunks if c.id == hyb.search(q, 1, qv)[0][0])


def test_hybrid_alpha_extremes_match_components(setup):
    chunks, emb, vecs = setup
    bm25 = BM25Retriever(chunks)
    vec = VectorRetriever(chunks, vecs, emb.model)
    q = "georeferencing map conversion"
    qv = emb.embed([q])[0]
    assert HybridRetriever(bm25, vec, 1.0).search(q, 1, qv)[0][0] == vec.search(q, 1, qv)[0][0]
    assert HybridRetriever(bm25, vec, 0.0).search(q, 1, qv)[0][0] == bm25.search(q, 1)[0][0]


def test_faiss_crud(tmp_path):
    store = FaissStore(4)
    v = np.eye(4, dtype="float32")
    store.add(["a", "b", "c"], v[:3])
    assert len(store) == 3
    assert store.search(v[1], 1)[0][0][0] == "b"
    np.testing.assert_allclose(store.get("c"), v[2])
    store.update("c", v[3])
    assert store.search(v[3], 1)[0][0][0] == "c"
    assert store.delete(["a"]) == 1 and len(store) == 2
    with pytest.raises(KeyError):
        store.add(["b"], v[:1])
    store.save(tmp_path / "idx")
    loaded = FaissStore.load(tmp_path / "idx")
    assert len(loaded) == 2 and loaded.search(v[1], 1)[0][0][0] == "b"


def test_embedding_cache_reuses(tmp_path):
    cache = EmbeddingCache(tmp_path)
    emb = HashEmbedder()
    a, new1 = cache.embed(emb, ["one text", "two text"])
    b, new2 = cache.embed(emb, ["two text", "one text", "three"])
    assert (new1, new2) == (2, 1)
    np.testing.assert_allclose(a[0], b[1])
