import pytest

from mp3.chunking import chunk_document, chunk_fixed, chunk_stats, cohesion_scores, sentence_spans
from mp3.schemas import ChunkingConfig


@pytest.mark.parametrize("size,overlap", [(64, 10), (128, 30), (256, 50)])
def test_fixed_offsets_and_word_boundaries(doc, size, overlap):
    text, pages = doc
    chunks = chunk_fixed(text, pages, ChunkingConfig(chunker="fixed_size", chunk_size=size, overlap=overlap))
    assert chunks
    for c in chunks:
        assert text[c.start_char : c.end_char] == c.text
        assert len(c.text) <= size
        # never ends or starts inside a word
        assert c.end_char == len(text) or not (text[c.end_char - 1].isalnum() and text[c.end_char].isalnum())
        assert c.start_char == 0 or not (text[c.start_char - 1].isalnum() and text[c.start_char].isalnum())
    # consecutive chunks overlap (or touch) and the whole text is covered
    for a, b in zip(chunks, chunks[1:]):
        assert b.start_char <= a.end_char + 1
        assert b.start_char > a.start_char
    assert chunks[-1].end_char == len(text.rstrip())
    assert chunk_stats(chunks, text)["mid_word_splits"] == 0


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        ChunkingConfig(chunker="fixed_size", chunk_size=100, overlap=100)


def test_sentence_chunks_group_sentences(doc):
    text, pages = doc
    spans, engine = sentence_spans(text, "spacy")
    assert engine == "spacy_sentencizer"
    assert len(spans) >= 12
    cfg = ChunkingConfig(chunker="sentence", sentences_per_chunk=3, sentence_overlap=1)
    chunks = chunk_document(text, pages, cfg)
    assert all(text[c.start_char : c.end_char] == c.text for c in chunks)
    assert all(c.metadata["sentences"] <= 3 for c in chunks)
    # each chunk after the first starts at the previous chunk's last sentence
    assert chunks[1].start_char < chunks[0].end_char


def test_semantic_respects_token_budget(doc):
    text, pages = doc
    cfg = ChunkingConfig(chunker="semantic", max_tokens=40)
    chunks = chunk_document(text, pages, cfg)
    assert len(chunks) >= 3
    for c in chunks:
        assert text[c.start_char : c.end_char] == c.text
        assert c.metadata["tokens"] <= 40 or c.metadata["sentences"] == 1


def test_cohesion_is_low_across_topic_change():
    text = ("Walls have layers. Wall layers have materials. Wall materials have thickness. "
            "Clash sets compare groups. Clash results list pairs. Clash groups use BCF.")
    spans, _ = sentence_spans(text, "spacy")
    scores = cohesion_scores(text, spans, window=2)
    assert min(range(len(scores)), key=lambda i: scores[i]) == 2  # the gap between walls and clashes


def test_chunk_ids_are_deterministic(doc):
    text, pages = doc
    cfg = ChunkingConfig(chunker="fixed_size", chunk_size=128, overlap=20)
    assert [c.id for c in chunk_fixed(text, pages, cfg)] == [c.id for c in chunk_fixed(text, pages, cfg)]


def test_page_numbers(doc):
    text, pages = doc
    chunks = chunk_fixed(text, pages, ChunkingConfig(chunker="fixed_size", chunk_size=128, overlap=0))
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 3
