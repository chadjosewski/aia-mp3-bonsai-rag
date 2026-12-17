"""End-to-end on one small PDF, offline: parse -> chunk -> QA (stub) -> embed (hash) -> grid -> rerank -> charts."""

import json
from pathlib import Path

import pymupdf
import pytest

from mp3 import grid
from mp3.charts import make_all
from mp3.config import Settings
from mp3.embeddings import HashEmbedder
from mp3.qa import sample_chunks
from mp3.rerank import LexicalOverlapReranker
from mp3.schemas import ChunkingConfig, QAExample, QASet

from .conftest import TEXT


class StubGenerator:
    """Builds a question from a chunk's rarest words, so the test needs no LLM."""

    model, prompt_version = "stub", "qa_stub"

    def generate_set(self, cfg, chunks, n, min_chars, seed, log=None):
        items = []
        for k, c in enumerate(sample_chunks(chunks, n, min_chars, seed)):
            words = sorted(set(w.strip(".,").lower() for w in c.text.split() if len(w) > 5))[:4]
            items.append(QAExample(question="Which part covers " + " ".join(words) + "?",
                                   relevant_chunk_ids=[c.id],
                                   metadata={"chunking_config": cfg.name, "chunk_method": cfg.chunker,
                                             "evidence": " ".join(c.text.split()[:4]),
                                             "half": "tune" if k % 2 == 0 else "heldout",
                                             "part": c.metadata.get("part", "")}))
        return QASet(chunking_config=cfg.name, generator_model="stub", prompt_version="qa_stub", items=items)


@pytest.fixture
def small_pdf(tmp_path):
    path = tmp_path / "book.pdf"
    doc = pymupdf.open()
    for part in TEXT.split("\n\n") * 3:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), part, fontsize=11)
    doc.save(path)
    return path


def test_full_pipeline(tmp_path, small_pdf, monkeypatch):
    from mp3.loop import Context, heldout, improve, run_grid

    monkeypatch.chdir(tmp_path)
    s = Settings(pdf=small_pdf, parser="pymupdf", token_counter="approx", runs_dir=tmp_path / "runs",
                 cache_dir=tmp_path / "runs" / "cache",
                 chunking=[ChunkingConfig(parser="pymupdf", chunker="fixed_size", chunk_size=64, overlap=10),
                           ChunkingConfig(parser="pymupdf", chunker="sentence", sentences_per_chunk=2,
                                          sentence_overlap=0)])
    s.qa.per_config, s.qa.min_chunk_chars = 20, 10
    run_dir = s.runs_dir / "run-001"
    grid.write_manifest(s, run_dir, "run-001")
    _, sets = grid.prepare_chunks(s, run_dir)
    qa_sets = grid.generate_qa(s, run_dir, sets, StubGenerator())
    embedders = [HashEmbedder(model="hash-a"), HashEmbedder(dim=128, model="hash-b")]
    ctx = Context(s, run_dir, sets, qa_sets, embedders, {"lexical": LexicalOverlapReranker()})
    scored = run_grid(ctx, "tune")
    # 2 chunking configs x (1 BM25 + 2 models x (vector + hybrid)) = 10 setups, all on the tune half
    assert len(scored) == 10 and all(sc.half == "tune" for sc in scored)
    assert all(sc.metrics.total_queries == 10 for sc in scored)  # 20 questions, half of them tune
    assert (run_dir / "results" / "experiments_tune.json").exists()
    assert len(list((run_dir / "rankings" / "tune").glob("*.json"))) == 10
    card = improve(ctx, scored, ["lexical"])
    steps = [row["step"] for row in card["card"]]
    assert steps[0].startswith("1 Grid best") and any("Context line" in x for x in steps)
    assert all(row["decision"] in ("baseline", "kept", "dropped") for row in card["card"])
    out = heldout(ctx)
    assert out["heldout"]["total_queries"] == 10
    with pytest.raises(SystemExit, match="already run"):
        heldout(ctx)
    forced = heldout(ctx, force=True)
    assert forced["forced_rerun"] and forced["previous_runs"]
    charts = make_all(run_dir, Path("visualizations"))
    assert len(charts) == 6 and all(p.exists() for p in charts)


class FailingGenerator(StubGenerator):
    def generate_set(self, cfg, chunks, n, min_chars, seed, log=None):
        return QASet(chunking_config=cfg.name, generator_model="stub", prompt_version="qa_stub", items=[],
                     dropped={"llm_error": 48})


def test_incomplete_qa_is_never_saved_or_used(tmp_path, small_pdf):
    s = Settings(pdf=small_pdf, parser="pymupdf", token_counter="approx", runs_dir=tmp_path / "runs",
                 cache_dir=tmp_path / "cache",
                 chunking=[ChunkingConfig(parser="pymupdf", chunker="fixed_size", chunk_size=64, overlap=10)])
    run_dir = s.runs_dir / "run-001"
    grid.write_manifest(s, run_dir, "run-001")
    _, sets = grid.prepare_chunks(s, run_dir)
    with pytest.raises(SystemExit, match="not saved"):
        grid.generate_qa(s, run_dir, sets, FailingGenerator())
    assert not list((run_dir / "qa").glob("*.json"))
    # an empty set left by an older version is moved aside and regenerated
    name = next(iter(sets))
    (run_dir / "qa" / f"{name}.json").write_text(
        QASet(chunking_config=name, generator_model="x", prompt_version="x", items=[]).model_dump_json())
    with pytest.raises(SystemExit, match="needs 20"):
        grid.load_qa(run_dir, sets)
    s.qa.per_config, s.qa.min_chunk_chars = 25, 10
    qa = grid.generate_qa(s, run_dir, sets, StubGenerator())
    assert len(qa[name].items) >= 20
    assert (run_dir / "qa" / f"{name}.incomplete.json").exists()


def test_truncated_qa_file_is_regenerated(tmp_path, small_pdf):
    s = Settings(pdf=small_pdf, parser="pymupdf", token_counter="approx", runs_dir=tmp_path / "runs",
                 cache_dir=tmp_path / "cache",
                 chunking=[ChunkingConfig(parser="pymupdf", chunker="fixed_size", chunk_size=64, overlap=10)])
    s.qa.per_config, s.qa.min_chunk_chars = 20, 10
    run_dir = s.runs_dir / "run-001"
    grid.write_manifest(s, run_dir, "run-001")
    _, sets = grid.prepare_chunks(s, run_dir)
    name = next(iter(sets))
    (run_dir / "qa").mkdir(parents=True, exist_ok=True)
    (run_dir / "qa" / f"{name}.json").write_bytes(b"")  # what a crash mid-write left behind
    qa = grid.generate_qa(s, run_dir, sets, StubGenerator())
    assert len(qa[name].items) >= 20


def test_non_ascii_questions_round_trip(tmp_path, small_pdf):
    path = tmp_path / "q.json"
    qa = QASet(chunking_config="c", generator_model="m", prompt_version="v",
               items=[QAExample(question="Where is the ▶ Play button — and ‘Run’?", relevant_chunk_ids=["x"])])
    grid.save_text(path, qa.model_dump_json())
    assert grid.read_qa(path).items[0].question.startswith("Where is the ▶")
