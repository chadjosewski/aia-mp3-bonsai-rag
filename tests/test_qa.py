from mp3.chunking import chunk_fixed
from mp3.qa import GeneratedQA, check_item, longest_shared_run, sample_chunks, validate_qa_set
from mp3.schemas import Chunk, ChunkingConfig, QAExample, QASet

CHUNK = Chunk(id="c-1", text="Set the map conversion in the Georeferencing panel. The eastings and northings "
              "come from the survey.", page_number=3, chunk_index=0, start_char=0, end_char=100,
              method="fixed_size")


def gen(**kw):
    base = dict(chunk_id="c-1", question_type="procedural",
                question="Where do I enter survey coordinates so the model sits in the right place?",
                answer="In the Georeferencing panel's map conversion.",
                evidence="Set the map conversion in the Georeferencing panel")
    base.update(kw)
    return GeneratedQA(**base)


def test_good_item_kept():
    assert check_item(gen(), CHUNK) is None


def test_rules_enforced_in_code():
    assert check_item(gen(chunk_id="c-2"), CHUNK) == "chunk_id_mismatch"
    assert check_item(gen(question="Where is it"), CHUNK) == "not_a_question"
    assert check_item(gen(question="What does this passage say about georeferencing?"), CHUNK) == "refers_to_the_passage"
    assert check_item(gen(evidence="a quote that is not in the chunk"), CHUNK) == "evidence_not_in_chunk"
    copied = "Where do the eastings and northings come from the survey?"
    assert check_item(gen(question=copied), CHUNK) == "copies_chunk_phrase"


def test_longest_shared_run():
    assert longest_shared_run("eastings and northings come from where?", CHUNK.text) == 5
    assert longest_shared_run("completely unrelated words here?", CHUNK.text) == 0


def test_sample_spreads_over_document(doc):
    text, pages = doc
    chunks = chunk_fixed(text, pages, ChunkingConfig(chunker="fixed_size", chunk_size=64, overlap=0))
    picked = sample_chunks(chunks, 4, 20, seed=1)
    assert len(picked) == 4
    idx = [c.chunk_index for c in picked]
    assert idx == sorted(idx) and idx[-1] > len(chunks) // 2


def test_validate_qa_set_catches_foreign_ids():
    qa = QASet(chunking_config="cfg", generator_model="m", prompt_version="qa_v1",
               items=[QAExample(question="q?", relevant_chunk_ids=["nope"], metadata={"chunking_config": "cfg"})])
    assert validate_qa_set(qa, [CHUNK])
    qa.items[0].relevant_chunk_ids = ["c-1"]
    assert validate_qa_set(qa, [CHUNK]) == []


def test_root_cause_unwraps_chain():
    from mp3.qa import root_cause

    class AuthenticationError(Exception):
        pass

    try:
        try:
            raise AuthenticationError("bad key")
        except AuthenticationError as inner:
            raise RuntimeError("retry failed") from inner
    except RuntimeError as outer:
        assert type(root_cause(outer)).__name__ == "AuthenticationError"


def test_one_question_per_stratum_covers_the_whole_book(doc):
    from mp3.qa import QAGenerator, strata

    text, pages = doc
    chunks = chunk_fixed(text, pages, ChunkingConfig(chunker="fixed_size", chunk_size=40, overlap=0))
    groups = strata(chunks, 5, 10, seed=2, tries=3)
    assert len(groups) == 5
    # strata are in book order and cover it end to end
    assert max(c.chunk_index for c in groups[-1]) >= len(chunks) - len(chunks) // 5

    gen = QAGenerator.__new__(QAGenerator)
    gen.model, gen.prompt_version, gen.workers = "stub", "v", 2
    calls = []

    def fake_one(chunk):
        calls.append(chunk.chunk_index)
        # the first candidate of every stratum fails the evidence check; the second passes
        tried = sum(1 for g in groups for c in g[:1] if c.id == chunk.id)
        words = [w for w in chunk.text.split() if w.isalpha()][:3]
        return GeneratedQA(chunk_id=chunk.id, question_type="factual",
                           question="Which part of Bonsai covers these ideas for a new user?",
                           answer="x", evidence=("not in chunk at all" if tried else " ".join(words)))

    gen.generate_one = fake_one
    qa = gen.generate_set(ChunkingConfig(chunker="fixed_size", chunk_size=40, overlap=0), chunks, 5, 10, seed=2,
                          tries=3)
    strata_kept = [i.metadata["stratum"] for i in qa.items]
    assert strata_kept == sorted(set(strata_kept))
    assert qa.dropped.get("evidence_not_in_chunk", 0) >= 1


def test_evidence_match_adds_chunks_that_hold_the_quote():
    from mp3.qa import relevant_sets

    other = CHUNK.model_copy(update={"id": "c-2", "text": "Reference: Set the map conversion in the Georeferencing panel."})
    unrelated = CHUNK.model_copy(update={"id": "c-3", "text": "Walls are drawn with the Wall tool."})
    qa = QASet(chunking_config="cfg", generator_model="m", prompt_version="v", items=[QAExample(
        question="Where do survey coordinates go?", relevant_chunk_ids=["c-1"],
        metadata={"evidence": "set the  map conversion in the georeferencing panel"})])
    assert relevant_sets(qa, [CHUNK, other, unrelated], "single_chunk") == [{"c-1"}]
    assert relevant_sets(qa, [CHUNK, other, unrelated], "evidence_match") == [{"c-1", "c-2"}]
