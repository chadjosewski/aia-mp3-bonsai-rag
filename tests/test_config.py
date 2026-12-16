from pathlib import Path

from mp3.config import Settings, load_settings

ROOT = Path(__file__).resolve().parents[1]


def test_example_config_loads():
    s = load_settings(ROOT / "config.example.toml")
    assert s.parser == "pymupdf"
    assert [c.short for c in s.chunking] == ["fixed_256_50", "fixed_512_100", "sent_5_1", "semantic_300", "structured_800"]
    assert all(c.parser == "pymupdf" for c in s.chunking)
    assert s.embedding.models == ["text-embedding-3-small", "text-embedding-3-large"]
    assert s.llm.model == ""  # must be chosen before a QA run


def test_defaults_share_one_parser():
    s = Settings(parser="pdfplumber")
    assert {c.parser for c in s.chunking} == {"pdfplumber"}
