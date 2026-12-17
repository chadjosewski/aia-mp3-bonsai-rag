import numpy as np
import pymupdf

from mp3.chunking import chunk_document
from mp3.loop import Setup, better
from mp3.parse import find_headings, heading_path_at, parse_pdf
from mp3.retrieval import BM25Retriever, HybridRetriever, VectorRetriever, index_text
from mp3.schemas import Chunk, ChunkingConfig, Metrics


def m(recall5, mrr):
    return Metrics(recall_at_k={"5": recall5}, precision_at_k={"5": 0}, mrr=mrr, map_score=mrr,
                   ndcg_at_k={"5": mrr}, total_queries=30, avg_retrieval_time=0)


def test_keep_rule_recall_first_then_mrr():
    assert better(m(0.97, 0.80), m(0.93, 0.95))      # recall up wins even if MRR falls
    assert better(m(0.93, 0.90), m(0.93, 0.85))      # same recall, MRR up
    assert not better(m(0.93, 0.85), m(0.93, 0.85))  # no change is not kept
    assert not better(m(0.90, 0.99), m(0.93, 0.80))


def test_setup_ids_name_each_change():
    st = Setup(chunking="pymupdf_sentence_sent5_overlap1", embedding_model="text-embedding-3-small", method="hybrid")
    assert st.id == "embed-3-small_sentence_sent5_overlap1_hybrid_a0.7"
    assert st.model_copy(update={"fusion": "rrf", "context_line": True,
                                 "reranker": "BAAI/bge-reranker-base"}).id.endswith("_rrf_ctx_rerank-bge-reranker-base")


def _chunks():
    texts = ["wall layers and materials", "clash sets compare groups", "georeference map conversion"]
    return [Chunk(id=f"c{i}", text=t, page_number=1, chunk_index=i, start_char=0, end_char=len(t),
                  method="fixed_size", metadata={"heading_path": ["Reference · Geometry", f"Panel {i}"]})
            for i, t in enumerate(texts)]


def test_rrf_puts_agreement_first():
    chunks = _chunks()
    vecs = np.eye(3, dtype="float32")
    bm = BM25Retriever(chunks)
    vec = VectorRetriever(chunks, vecs, "toy")
    hyb = HybridRetriever(bm, vec, fusion="rrf")
    s = hyb.combined("clash sets", np.array([0, 1, 0], dtype="float32"))
    assert int(np.argmax(s)) == 1  # rank 1 in both lists
    assert s[1] == 2 / 61  # 1/(60+1) twice
    assert hyb.name == "hybrid_toy_rrf60"


def test_context_line_only_changes_what_is_indexed():
    c = _chunks()[0]
    assert index_text(c, False) == c.text
    assert index_text(c, True) == "From: Reference · Geometry > Panel 0\nwall layers and materials"
    bare = c.model_copy(update={"metadata": {}})
    assert index_text(bare, True) == bare.text


def _pdf_with_headings(path):
    doc = pymupdf.open()
    page = doc.new_page()
    y = 60
    for text, size, font in [("Walls", 20, "hebo"), ("Wall layers", 14, "hebo"),
                              ("A wall has layers. Each layer has a material.", 10.5, "helv"),
                              ("Clash detection", 14, "hebo"), ("Clash sets compare two groups.", 10.5, "helv")]:
        page.insert_text((50, y), text, fontsize=size, fontname=font)
        y += 30
    doc.save(path)


def test_find_headings_and_structured_chunks(tmp_path):
    pdf = tmp_path / "h.pdf"
    _pdf_with_headings(pdf)
    doc, pages = parse_pdf(pdf, "pymupdf")
    heads = find_headings(pdf, pages)
    assert [(lv, t) for _, lv, t in heads] == [(1, "Walls"), (2, "Wall layers"), (2, "Clash detection")]
    assert heading_path_at(heads, doc.index("Clash sets")) == ["Walls", "Clash detection"]
    cfg = ChunkingConfig(parser="pymupdf", chunker="structured", max_chars=800)
    chunks = chunk_document(doc, pages, cfg, {}, "spacy", heads)
    assert [c.text.split("\n")[0] for c in chunks] == ["Walls", "Wall layers", "Clash detection"]
    assert chunks[2].metadata["heading_path"] == ["Walls", "Clash detection"]
    assert all(doc[c.start_char:c.end_char] == c.text for c in chunks)


def test_structured_splits_long_sections_at_sentences(tmp_path):
    pdf = tmp_path / "h.pdf"
    _pdf_with_headings(pdf)
    doc, pages = parse_pdf(pdf, "pymupdf")
    heads = find_headings(pdf, pages)
    cfg = ChunkingConfig(parser="pymupdf", chunker="structured", max_chars=30)
    chunks = chunk_document(doc, pages, cfg, {}, "spacy", heads)
    assert len(chunks) > 3
    assert all(c.text[-1] in ".s" or c.text.split("\n")[0] in ("Walls",) or len(c.text) <= 30 for c in chunks)


def test_brief_rule_mrr_first_above_the_recall_floor():
    assert better(m(0.933, 0.908), m(1.000, 0.829), "brief_mrr")      # both reach 0.90: MRR decides
    assert not better(m(0.933, 0.908), m(1.000, 0.829), "guide_recall")
    assert better(m(0.900, 0.700), m(0.867, 0.950), "brief_mrr")      # only one reaches the floor
    assert better(m(0.967, 0.90), m(0.933, 0.90), "brief_mrr")        # equal MRR: recall breaks the tie
    assert not better(m(0.95, 0.85), m(0.95, 0.85), "brief_mrr")
