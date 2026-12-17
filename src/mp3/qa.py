"""Synthetic QA generation, one dataset per chunking configuration (never shared across configs).

Each question is generated from one chunk of one configuration with Instructor-enforced structured
output, and its ground truth is that chunk's id. The rules that make a question usable are checked
in code, not left to the prompt, and every dropped item is counted by reason:

- the model must echo the chunk id it was given (alignment check);
- its evidence quote must occur in the chunk (the answer is grounded there);
- the question must not copy a run of 6+ words from the chunk (too easy, a BM25 giveaway);
- it must not refer to "this passage/section/text" (unanswerable without the chunk in hand).
"""

from __future__ import annotations

import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .schemas import Chunk, ChunkingConfig, QAExample, QASet

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
MIN_QA = 20  # the brief's minimum per chunking configuration
FATAL_ERRORS = ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError")


def root_cause(exc: BaseException) -> BaseException:
    """The innermost exception (Instructor wraps API errors in its retry exception)."""
    seen = set()
    while id(exc) not in seen:
        seen.add(id(exc))
        nxt = exc.__cause__ or exc.__context__
        if nxt is None:
            break
        exc = nxt
    return exc
COPY_NGRAM = 6
_DEICTIC = re.compile(r"\b(this|the above|the given|the following)\s+(passage|section|text|chunk|excerpt|paragraph|document)\b",
                      re.I)


class GeneratedQA(BaseModel):
    """What the LLM returns for one chunk."""

    chunk_id: str = Field(description="Copy the CHUNK_ID you were given, exactly.")
    question_type: Literal["factual", "conceptual", "procedural", "troubleshooting"]
    question: str = Field(description="A natural question a Bonsai user might ask; answerable from the chunk alone.")
    answer: str = Field(description="A short answer, taken from the chunk.")
    evidence: str = Field(description="A short exact quote (5-25 words) from the chunk that supports the answer.")


def load_prompt(version: str) -> str:
    return (PROMPTS_DIR / f"{version}.md").read_text(encoding="utf-8")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def longest_shared_run(question: str, chunk_text: str) -> int:
    """Length in words of the longest word sequence the question copies verbatim from the chunk."""
    q = _words(question)
    c = " " + " ".join(_words(chunk_text)) + " "
    best = 0
    for i in range(len(q)):
        n = best + 1
        while i + n <= len(q) and " " + " ".join(q[i : i + n]) + " " in c:
            best = n
            n += 1
    return best


def check_item(gen: GeneratedQA, chunk: Chunk) -> str | None:
    """Return the reason an item is rejected, or None if it is kept."""
    if gen.chunk_id.strip() != chunk.id:
        return "chunk_id_mismatch"
    if not gen.question.strip().endswith("?"):
        return "not_a_question"
    if len(_words(gen.question)) < 5:
        return "question_too_short"
    if _DEICTIC.search(gen.question):
        return "refers_to_the_passage"
    if not gen.answer.strip():
        return "empty_answer"
    if len(_words(gen.evidence)) < 3 or _norm(gen.evidence) not in _norm(chunk.text):
        return "evidence_not_in_chunk"
    if longest_shared_run(gen.question, chunk.text) >= COPY_NGRAM:
        return "copies_chunk_phrase"
    return None


def strata(chunks: list[Chunk], n: int, min_chars: int, seed: int, tries: int = 4) -> list[list[Chunk]]:
    """Split the book into n equal strata of chunks; for each, up to `tries` candidates in random order.

    One question is kept per stratum (the first candidate that passes every check), so the QA set
    covers the whole book evenly, front matter to the last Reference page.
    """
    pool = [c for c in chunks if len(c.text) >= min_chars]
    rng = random.Random(seed)
    n = min(n, len(pool))
    edges = [round(i * len(pool) / n) for i in range(n + 1)]
    out = []
    for i in range(n):
        members = pool[edges[i] : edges[i + 1]]
        out.append(rng.sample(members, min(tries, len(members))))
    return out


def sample_chunks(chunks: list[Chunk], n: int, min_chars: int, seed: int) -> list[Chunk]:
    """First candidate of each stratum (one chunk per stratum, spread over the whole book)."""
    return [s[0] for s in strata(chunks, n, min_chars, seed)]


class QAGenerator:
    def __init__(self, model: str, api_key: str, base_url: str | None = None, prompt_version: str = "qa_v1",
                 temperature: float | None = None, max_retries: int = 3, timeout_s: float = 60.0, workers: int = 4):
        import instructor
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s)
        mode = instructor.Mode.TOOLS if base_url is None else instructor.Mode.JSON
        self.client = instructor.from_openai(client, mode=mode)
        self.model, self.prompt_version = model, prompt_version
        self.system = load_prompt(prompt_version)
        self.temperature, self.max_retries, self.workers = temperature, max_retries, workers

    def generate_one(self, chunk: Chunk) -> GeneratedQA:
        user = f"CHUNK_ID: {chunk.id}\nPAGE: {chunk.page_number}\n\nCHUNK:\n<<<\n{chunk.text}\n>>>"
        extra = {} if self.temperature is None else {"temperature": self.temperature}
        return self.client.chat.completions.create(
            model=self.model,
            response_model=GeneratedQA,
            max_retries=self.max_retries,
            **extra,
            messages=[{"role": "system", "content": self.system}, {"role": "user", "content": user}],
        )

    def generate_set(self, cfg: ChunkingConfig, chunks: list[Chunk], n: int, min_chars: int, seed: int,
                     tries: int = 4, log=None) -> QASet:
        """One question per stratum of the book: try the stratum's candidates in order, keep the first
        that passes every check. A stratum whose candidates all fail is left out and counted."""
        dropped: dict[str, int] = {}

        def attempt(chunk):
            try:
                return self.generate_one(chunk), None
            except Exception as e:  # validation failures after retries, API errors: log and skip
                cause = root_cause(e)
                if type(cause).__name__ in FATAL_ERRORS:
                    raise SystemExit(f"QA generation stopped: {type(cause).__name__}: {str(cause)[:300]}\n"
                                     "Check the API key and model name; nothing was saved.") from e
                return None, f"{type(e).__name__} ({type(cause).__name__}: {str(cause)[:120]})"

        def run_stratum(index_and_candidates):
            index, candidates = index_and_candidates
            reasons = []
            for chunk in candidates:
                gen, err = attempt(chunk)
                reason = "llm_error" if err else check_item(gen, chunk)
                if reason is None:
                    return index, chunk, gen, reasons
                reasons.append((reason, err or getattr(gen, "question", "")))
            return index, None, None, reasons

        groups = list(enumerate(strata(chunks, n, min_chars, seed, tries)))
        # One stratum first, so a bad key or model name stops the run before parallel failures.
        results = [run_stratum(groups[0])]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results += list(pool.map(run_stratum, groups[1:]))
        items: list[QAExample] = []
        for index, chunk, gen, reasons in sorted(results, key=lambda r: r[0]):
            for reason, detail in reasons:
                dropped[reason] = dropped.get(reason, 0) + 1
                if log:
                    log(f"[{cfg.short}] stratum {index} dropped ({reason}): {detail!r}")
            if chunk is None:
                dropped["stratum_without_question"] = dropped.get("stratum_without_question", 0) + 1
                continue
            items.append(QAExample(
                question=gen.question.strip(),
                relevant_chunk_ids=[chunk.id],
                metadata={"source_page": chunk.page_number, "chunk_method": cfg.chunker,
                          "chunking_config": cfg.name, "question_type": gen.question_type,
                          "answer": gen.answer, "evidence": gen.evidence, "synthetic": True,
                          "stratum": index, "chunk_index": chunk.chunk_index,
                          "half": "tune" if index % 2 == 0 else "heldout",
                          "part": chunk.metadata.get("part", ""),
                          "generation_method": f"{self.model}:{self.prompt_version}"},
            ))
        return QASet(chunking_config=cfg.name, generator_model=self.model, prompt_version=self.prompt_version,
                     items=items, dropped=dropped)


def relevant_sets(qa: QASet, chunks: list[Chunk], rule: str, labels: dict | None = None) -> list[set[str]]:
    """Ground truth per question under a relevance rule.

    single_chunk: the chunk the question was generated from.
    evidence_match: that chunk plus every chunk of the same configuration whose text contains the
    question's evidence quote verbatim (whitespace and case normalised). The book states many facts
    in more than one place (chapter, Reference panel, operator index), so a chunk holding the same
    quoted sentence answers the question as well as the source does. No judgement is involved.
    """
    if rule == "single_chunk":
        return [set(i.relevant_chunk_ids) for i in qa.items]
    if rule == "judged":
        # evidence_match plus every pooled chunk the judge found to answer the question (D-PLAN.111)
        base = relevant_sets(qa, chunks, "evidence_match")
        if labels is None:
            raise SystemExit("the 'judged' ground truth needs labels: run `mp3 label` first")
        out = []
        for i, (item, rel) in enumerate(zip(qa.items, base)):
            lab = labels.get(str(i))
            if lab is None or lab.get("question") != item.question:
                raise SystemExit(f"no judge labels for question {item.question!r}: run `mp3 label` first")
            out.append(rel | {cid for cid, v in lab["verdicts"].items() if v == "yes"})
        return out
    if rule != "evidence_match":
        raise ValueError(f"unknown relevance rule {rule}")
    texts = [(c.id, _norm(c.text)) for c in chunks]
    out = []
    for item in qa.items:
        ev = _norm(item.metadata.get("evidence", ""))
        extra = {cid for cid, t in texts if ev and ev in t} if len(ev.split()) >= 3 else set()
        out.append(set(item.relevant_chunk_ids) | extra)
    return out


def validate_qa_set(qa: QASet, chunks: list[Chunk]) -> list[str]:
    """Problems that make a QA set unusable for this configuration (empty list = valid)."""
    ids = {c.id for c in chunks}
    problems = [f"unknown chunk id {cid}" for item in qa.items for cid in item.relevant_chunk_ids if cid not in ids]
    if any(item.metadata.get("chunking_config") != qa.chunking_config for item in qa.items):
        problems.append("item from another chunking configuration")
    return problems
