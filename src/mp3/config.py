"""Run configuration, validated with Pydantic and read from a TOML file (config.toml, kept out of Git)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from .schemas import ChunkingConfig, ParserName

DEFAULT_CHUNKING = [
    ChunkingConfig(chunker="fixed_size", chunk_size=256, overlap=50),
    ChunkingConfig(chunker="fixed_size", chunk_size=512, overlap=100),
    ChunkingConfig(chunker="sentence", sentences_per_chunk=5, sentence_overlap=1),
    ChunkingConfig(chunker="semantic", max_tokens=300),
    ChunkingConfig(chunker="structured", max_chars=800),
]


class LLMSettings(BaseModel):
    provider: str = "openai"  # "openai" or "openrouter"
    model: str = ""  # must be set in config.toml; no default model is assumed
    base_url: str | None = None  # set for OpenRouter: https://openrouter.ai/api/v1
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = None  # None: not sent (GPT-5-family models may reject it)
    max_retries: int = 3
    timeout_s: float = 60.0


class EmbeddingSettings(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["text-embedding-3-small", "text-embedding-3-large"])
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str | None = None
    batch_size: int = 128
    workers: int = 4
    max_retries: int = 5
    timeout_s: float = 60.0


class QASettings(BaseModel):
    per_config: int = 60  # the brief requires at least 20; 60 gives a 30-question tune half and held-out half
    min_chunk_chars: int = 120  # chunks shorter than this rarely hold a self-contained fact
    prompt_version: str = "qa_v1"
    seed: int = 13
    workers: int = 4
    # "evidence_match": a question's relevant chunks are its source chunk plus every chunk of the same
    # configuration that contains its exact evidence quote (D-PLAN.108). "single_chunk": the source only.
    relevance: str = "evidence_match"  # or "judged" (D-PLAN.111) or "single_chunk"


class RetrievalSettings(BaseModel):
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10, 20])
    hybrid_alpha: float = 0.7  # weight of the vector score in hybrid retrieval
    hybrid_pool: int = 50  # candidates taken from each method before fusion
    keep_rule: str = "brief_mrr"  # "brief_mrr" (D-PLAN.110) or "guide_recall" (the search guide's rule)


class JudgeSettings(BaseModel):
    """Pooled relevance judging (D-PLAN.111). Model, key and endpoint default to [llm]'s."""

    model: str = ""
    prompt_version: str = "judge_v1"
    pool_depth: int = 10  # per grid setup: chunks ranked above the source, or its top 10
    workers: int = 4
    spotcheck_n: int = 20


class RerankSettings(BaseModel):
    kind: str = "cross_encoder"  # "cross_encoder" (open source) or "cohere"
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # tried one at a time in the improvement loop, after the context line and RRF
    models: list[str] = Field(default_factory=lambda: ["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"])
    top_n: int = 20  # rerank this many first-stage results
    api_key_env: str = "COHERE_API_KEY"


class Settings(BaseModel):
    pdf: Path = Path("data/bonsai-book-v1.4.pdf")
    parser: ParserName = "pymupdf"  # chosen by the parser comparison (ITERATION_LOG.md, iteration 1)
    sentence_engine: str = "spacy"  # "spacy" or "nltk"; changes sentence and semantic chunk boundaries
    token_counter: str = "tiktoken"  # "tiktoken" or "approx" (tests only)
    runs_dir: Path = Path("runs")
    cache_dir: Path = Path("runs/cache")
    chunking: list[ChunkingConfig] = Field(default_factory=lambda: list(DEFAULT_CHUNKING))
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    qa: QASettings = Field(default_factory=QASettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    judge: JudgeSettings = Field(default_factory=JudgeSettings)

    @model_validator(mode="after")
    def _one_parser(self):
        # Every chunking config uses the run's one parser (the brief: keep the parser consistent).
        self.chunking = [c.model_copy(update={"parser": self.parser}) for c in self.chunking]
        if self.sentence_engine not in ("spacy", "nltk"):
            raise ValueError("sentence_engine must be spacy or nltk")
        return self


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path or os.environ.get("MP3_CONFIG", "config.toml"))
    if not path.exists():
        return Settings()
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return Settings.model_validate(data)


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set. Export it in your shell; keys are never stored in the repository.")
    return value
