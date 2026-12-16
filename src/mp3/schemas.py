"""Pydantic data models: chunks, QA examples, chunking configurations and experiment results.

Field names follow the course brief's data models so results can be compared with the reference.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ChunkMethod = Literal["fixed_size", "sentence", "semantic", "structured"]
ParserName = Literal["pdfplumber", "pymupdf"]
RetrievalKind = Literal["bm25", "vector", "hybrid"]


class Page(BaseModel):
    number: int  # 1-based page number in the PDF
    text: str
    start_char: int  # offset of this page's text in the joined document text


class Chunk(BaseModel):
    id: str
    text: str
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int
    method: ChunkMethod
    metadata: dict = Field(default_factory=dict)


class ChunkingConfig(BaseModel):
    parser: ParserName = "pdfplumber"
    chunker: ChunkMethod
    chunk_size: int | None = None  # characters, fixed_size only
    overlap: int | None = None  # characters, fixed_size only
    sentences_per_chunk: int | None = None  # sentence only
    sentence_overlap: int | None = None  # sentence only
    max_tokens: int | None = None  # semantic only
    max_chars: int | None = None  # structured only: longer sections are split at sentence ends

    @field_validator("overlap")
    @classmethod
    def _overlap_below_size(cls, v, info):
        size = info.data.get("chunk_size")
        if v is not None and size is not None and v >= size:
            raise ValueError("overlap must be smaller than chunk_size")
        return v

    @property
    def name(self) -> str:
        """Stable name, in the brief's style: pdfplumber_fixed_size_chunk_size256_overlap50."""
        parts = [self.parser, self.chunker]
        if self.chunker == "fixed_size":
            parts += [f"chunk_size{self.chunk_size}", f"overlap{self.overlap}"]
        elif self.chunker == "sentence":
            parts += [f"sent{self.sentences_per_chunk}", f"overlap{self.sentence_overlap or 0}"]
        elif self.chunker == "semantic":
            parts += [f"maxtok{self.max_tokens}"]
        else:
            parts += [f"maxchars{self.max_chars}"]
        return "_".join(parts)

    @property
    def short(self) -> str:
        if self.chunker == "fixed_size":
            return f"fixed_{self.chunk_size}_{self.overlap}"
        if self.chunker == "sentence":
            return f"sent_{self.sentences_per_chunk}_{self.sentence_overlap or 0}"
        if self.chunker == "semantic":
            return f"semantic_{self.max_tokens}"
        return f"structured_{self.max_chars}"


class QAExample(BaseModel):
    question: str
    relevant_chunk_ids: list[str]
    metadata: dict = Field(default_factory=dict)

    @field_validator("relevant_chunk_ids")
    @classmethod
    def _non_empty(cls, v):
        if not v:
            raise ValueError("relevant_chunk_ids must not be empty")
        return v


class QASet(BaseModel):
    chunking_config: str
    generator_model: str
    prompt_version: str
    items: list[QAExample]
    dropped: dict[str, int] = Field(default_factory=dict)  # reason -> count


class Metrics(BaseModel):
    recall_at_k: dict[str, float]
    precision_at_k: dict[str, float]
    mrr: float
    map_score: float
    ndcg_at_k: dict[str, float]
    total_queries: int
    avg_retrieval_time: float


class ExperimentResult(BaseModel):
    experiment_id: str
    embedding_model: str | None  # None for BM25
    chunking_method: str
    chunker: ChunkMethod
    retrieval_method: str
    retrieval_kind: RetrievalKind
    use_reranking: bool = False
    reranker: str | None = None
    hybrid_alpha: float | None = None
    ground_truth: str = "single_chunk"  # the relevance rule `metrics` is scored under
    metrics: Metrics
    metrics_single_chunk: Metrics | None = None  # the same rankings scored with one relevant chunk


class BestConfiguration(BaseModel):
    metric: str
    experiment_id: str
    score: float
    meets_targets: dict[str, bool]


class RunManifest(BaseModel):
    run_id: str
    created: str
    pdf_sha256: str
    parser: str
    qa_model: str
    qa_prompt_version: str
    qa_sampler: str = "first_n_v1"  # how QA chunks were chosen; runs before 2026-12-16 16:40 used first_n_v1
    embedding_models: list[str]
    chunking_configs: list[str]
    hybrid_alpha: float
    k_values: list[int]
    notes: str = ""


def stable_chunk_id(config_name: str, index: int, text: str) -> str:
    """Deterministic chunk id, so re-chunking the same PDF gives the same ids (cached QA stays valid)."""
    h = hashlib.sha256(f"{config_name}|{index}|{text}".encode()).hexdigest()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def dump_jsonl(path, models) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for m in models:
            f.write(m.model_dump_json() + "\n")


def load_jsonl(path, model):
    with open(path, encoding="utf-8") as f:
        return [model.model_validate(json.loads(line)) for line in f if line.strip()]
