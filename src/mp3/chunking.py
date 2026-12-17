"""Three chunking strategies over the joined PDF text: fixed-size, sentence-based and semantic.

Every chunk keeps exact character offsets into the document text, so `text == doc[start:end]`.

- fixed_size: character windows that never split a word; the overlap is snapped to a word start.
- sentence: N sentences per chunk with a sentence overlap (NLTK Punkt; spaCy's rule-based
  sentencizer if the Punkt data is not installed).
- semantic: spaCy sentences grouped by lexical cohesion (a TextTiling-style score between the
  sentences before and after each gap), cut at low-cohesion gaps and never above `max_tokens`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from .parse import heading_path_at, page_for_offset
from .schemas import Chunk, ChunkingConfig, Page, stable_chunk_id

_WS = re.compile(r"\s")
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the a an and or of to in on for is are be it this that with as by at from you your can "
    "if its it's not no but so then than into each which when what how there their they".split()
)
MAX_SENTENCE_CHARS = 600  # longer "sentences" (tables, lists without full stops) are cut at line breaks


# ----------------------------------------------------------------------------- helpers
TOKEN_COUNTER = "tiktoken"  # "tiktoken" (cl100k_base, the text-embedding-3 tokenizer) or "approx"


def set_token_counter(kind: str) -> None:
    """Choose the token counter for the semantic chunker. It changes chunk boundaries, so a run records it."""
    global TOKEN_COUNTER
    if kind not in ("tiktoken", "approx"):
        raise ValueError(kind)
    TOKEN_COUNTER = kind


@lru_cache(maxsize=1)
def _encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if TOKEN_COUNTER == "approx":
        return max(1, round(len(text) / 4))  # rough English average; for offline tests only
    return len(_encoder().encode(text, disallowed_special=()))


def _make_chunk(doc: str, pages: list[Page], cfg: ChunkingConfig, idx: int, start: int, end: int,
                extra: dict | None = None) -> Chunk:
    # trim surrounding whitespace without losing the offsets
    while start < end and doc[start].isspace():
        start += 1
    while end > start and doc[end - 1].isspace():
        end -= 1
    text = doc[start:end]
    meta = {"parser": cfg.parser, "config": cfg.name}
    meta.update({k: v for k, v in cfg.model_dump().items() if v is not None and k not in ("parser", "chunker")})
    if extra:
        meta.update(extra)
    if cfg.chunker == "semantic":
        meta["token_counter"] = TOKEN_COUNTER
    return Chunk(
        id=stable_chunk_id(cfg.name, idx, text),
        text=text,
        page_number=page_for_offset(pages, start),
        chunk_index=idx,
        start_char=start,
        end_char=end,
        method=cfg.chunker,
        metadata=meta,
    )


# ----------------------------------------------------------------------------- fixed size
def chunk_fixed(doc: str, pages: list[Page], cfg: ChunkingConfig) -> list[Chunk]:
    size, overlap = cfg.chunk_size, cfg.overlap or 0
    assert size and size > overlap >= 0
    chunks, start, n = [], 0, len(doc)
    while start < n:
        while start < n and doc[start].isspace():
            start += 1
        if start >= n:
            break
        end = min(start + size, n)
        if end < n and not doc[end].isspace():
            # back off to the last whitespace inside the window so no word is split
            cut = max(doc.rfind(" ", start, end), doc.rfind("\n", start, end))
            if cut > start + size // 2:
                end = cut
            else:  # a single very long token: extend forward to its end instead
                m = _WS.search(doc, end)
                end = m.start() if m else n
        chunks.append(_make_chunk(doc, pages, cfg, len(chunks), start, end))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)
        # snap the next start forward to the beginning of a word
        if nxt > 0 and not doc[nxt - 1].isspace():
            m = _WS.search(doc, nxt)
            nxt = m.start() if m and m.start() < end else end
        start = nxt
    return chunks


# ----------------------------------------------------------------------------- sentences
def _split_long(doc: str, start: int, end: int) -> list[tuple[int, int]]:
    """Cut an over-long sentence span at line breaks (tables and lists have no full stops)."""
    if end - start <= MAX_SENTENCE_CHARS:
        return [(start, end)]
    out, s = [], start
    for m in re.finditer(r"\n", doc[start:end]):
        pos = start + m.start()
        if pos - s >= MAX_SENTENCE_CHARS // 2:
            out.append((s, pos))
            s = pos + 1
    out.append((s, end))
    return [(a, b) for a, b in out if doc[a:b].strip()]


@lru_cache(maxsize=1)
def _punkt():
    """NLTK Punkt; needs the punkt_tab data (python -m nltk.downloader punkt_tab)."""
    from nltk.tokenize import PunktTokenizer

    try:
        return PunktTokenizer("english")
    except LookupError as e:
        raise SystemExit("NLTK punkt_tab data is missing: run `python -m nltk.downloader punkt_tab` "
                         "or set sentence_engine = \"spacy\" in config.toml") from e


@lru_cache(maxsize=1)
def _spacy_nlp():
    import spacy

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    nlp.max_length = 5_000_000
    return nlp


def sentence_spans(doc: str, engine: str = "spacy") -> tuple[list[tuple[int, int]], str]:
    """Sentence spans over the whole document, and the engine that produced them.

    engine: "spacy" (rule-based sentencizer, no model download) or "nltk" (Punkt).
    """
    if engine not in ("spacy", "nltk"):
        raise ValueError(engine)
    spans: list[tuple[int, int]] = []
    tok = _punkt() if engine == "nltk" else None
    # Pages are joined with blank lines; split there first so no sentence crosses a page break.
    for m in re.finditer(r"(?s).+?(?=\n\n|\Z)", doc):
        a, b = m.start(), m.end()
        if not doc[a:b].strip():
            continue
        if tok is not None:
            raw = [(a + s, a + e) for s, e in tok.span_tokenize(doc[a:b])]
        else:
            raw = [(a + s.start_char, a + s.end_char) for s in _spacy_nlp()(doc[a:b]).sents]
        for s, e in raw:
            spans.extend(_split_long(doc, s, e))
    return spans, "nltk_punkt" if tok is not None else "spacy_sentencizer"


def chunk_sentences(doc: str, pages: list[Page], cfg: ChunkingConfig,
                    spans: list[tuple[int, int]] | None = None, engine: str = "") -> list[Chunk]:
    n_per, ov = cfg.sentences_per_chunk, cfg.sentence_overlap or 0
    assert n_per and n_per > ov >= 0
    if spans is None:
        spans, engine = sentence_spans(doc)
    chunks, i = [], 0
    while i < len(spans):
        group = spans[i : i + n_per]
        chunks.append(_make_chunk(doc, pages, cfg, len(chunks), group[0][0], group[-1][1],
                                  {"sentences": len(group), "sentence_engine": engine}))
        if i + n_per >= len(spans):
            break
        i += n_per - ov
    return chunks


# ----------------------------------------------------------------------------- semantic
def _bow(text: str) -> Counter:
    return Counter(t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1)


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))


def cohesion_scores(doc: str, spans: list[tuple[int, int]], window: int = 3) -> list[float]:
    """Score for the gap after each sentence i: similarity of the `window` sentences before and after."""
    bows = [_bow(doc[s:e]) for s, e in spans]
    scores = []
    for i in range(len(spans) - 1):
        left = sum((bows[j] for j in range(max(0, i - window + 1), i + 1)), Counter())
        right = sum((bows[j] for j in range(i + 1, min(len(spans), i + 1 + window))), Counter())
        scores.append(_cos(left, right))
    return scores


def chunk_semantic(doc: str, pages: list[Page], cfg: ChunkingConfig,
                   spans: list[tuple[int, int]] | None = None, engine: str = "",
                   quantile: float = 0.25) -> list[Chunk]:
    max_tok = cfg.max_tokens
    assert max_tok and max_tok > 0
    if spans is None:
        spans, engine = sentence_spans(doc)
    min_tok = max_tok // 3
    gaps = cohesion_scores(doc, spans)
    threshold = sorted(gaps)[int(quantile * (len(gaps) - 1))] if gaps else 0.0
    toks = [count_tokens(doc[s:e]) for s, e in spans]
    page_break = {i for i in range(len(spans) - 1) if "\n\n" in doc[spans[i][1] : spans[i + 1][0]]}

    chunks, cur_start, cur_tok = [], 0, 0
    for i, t in enumerate(toks):
        cur_tok += t
        last = i == len(spans) - 1
        nxt = toks[i + 1] if not last else 0
        cut = last or cur_tok + nxt > max_tok
        if not cut and cur_tok >= min_tok and (gaps[i] <= threshold or i in page_break and gaps[i] < 0.5):
            cut = True
        if cut:
            chunks.append(_make_chunk(doc, pages, cfg, len(chunks), spans[cur_start][0], spans[i][1],
                                      {"sentences": i - cur_start + 1, "tokens": cur_tok,
                                       "sentence_engine": engine,
                                       "cohesion_threshold": round(threshold, 4)}))
            cur_start, cur_tok = i + 1, 0
    return chunks


# ----------------------------------------------------------------------------- structured
def chunk_structured(doc: str, pages: list[Page], cfg: ChunkingConfig, headings: list[tuple[int, int, str]],
                     spans: list[tuple[int, int]], engine: str = "") -> list[Chunk]:
    """Cut where the book cuts: one chunk per section (level 1-2 heading), heading line included.

    Sub-section headings (level 3) stay inside their section. A section longer than max_chars is
    split at sentence ends into roughly equal parts, each starting with the section's heading path
    in its metadata. This is the structure-aware chunking of the course's search guide.
    """
    limit = cfg.max_chars
    assert limit and limit > 0
    cuts = sorted({off for off, level, _ in headings if level <= 2} | {0}) + [len(doc)]
    chunks: list[Chunk] = []
    starts = [s for s, _ in spans]
    import bisect

    for a, b in zip(cuts, cuts[1:]):
        if not doc[a:b].strip():
            continue
        if b - a <= limit:
            pieces = [(a, b)]
        else:
            n = -(-(b - a) // limit)  # number of parts
            target = (b - a) / n
            pieces, s0 = [], a
            for k in range(1, n):
                want = a + round(k * target)
                i = bisect.bisect_left(starts, want)
                cand = [starts[j] for j in (i - 1, i) if 0 <= j < len(starts) and s0 < starts[j] < b]
                cut = min(cand, key=lambda x: abs(x - want)) if cand else want
                if cut > s0:
                    pieces.append((s0, cut))
                    s0 = cut
            pieces.append((s0, b))
        for x, y in pieces:
            if doc[x:y].strip():
                chunks.append(_make_chunk(doc, pages, cfg, len(chunks), x, y, {"sentence_engine": engine}))
    return chunks


# ----------------------------------------------------------------------------- dispatch
def chunk_document(doc: str, pages: list[Page], cfg: ChunkingConfig,
                   sentence_cache: dict | None = None, sentence_engine: str = "spacy",
                   headings: list[tuple[int, int, str]] | None = None) -> list[Chunk]:
    """Chunk with cfg; if headings are given, every chunk gets its heading path and book part."""
    cache = sentence_cache if sentence_cache is not None else {}
    if cfg.chunker != "fixed_size" and "spans" not in cache:
        cache["spans"], cache["engine"] = sentence_spans(doc, sentence_engine)
    if cfg.chunker == "fixed_size":
        chunks = chunk_fixed(doc, pages, cfg)
    elif cfg.chunker == "sentence":
        chunks = chunk_sentences(doc, pages, cfg, cache["spans"], cache["engine"])
    elif cfg.chunker == "semantic":
        chunks = chunk_semantic(doc, pages, cfg, cache["spans"], cache["engine"])
    else:
        if not headings:
            raise ValueError("the structured chunker needs the PDF's headings")
        chunks = chunk_structured(doc, pages, cfg, headings, cache["spans"], cache["engine"])
    if headings:
        for c in chunks:
            path = heading_path_at(headings, c.start_char)
            c.metadata["heading_path"] = path
            c.metadata["part"] = "reference" if path and path[0].startswith("Reference") else "chapters"
    return chunks


def chunk_stats(chunks: list[Chunk], doc: str) -> dict:
    lengths = [len(c.text) for c in chunks]
    mid_word = sum(
        1 for c in chunks
        if c.end_char < len(doc) and doc[c.end_char - 1].isalnum() and doc[c.end_char].isalnum()
    )
    ends_sentence = sum(1 for c in chunks if c.text.rstrip()[-1:] in ".!?:)|\"'")
    return {
        "total_chunks": len(chunks),
        "avg_chars": round(sum(lengths) / max(1, len(lengths)), 1),
        "min_chars": min(lengths, default=0),
        "max_chars": max(lengths, default=0),
        "mid_word_splits": mid_word,
        "share_ending_at_sentence": round(ends_sentence / max(1, len(chunks)), 3),
    }
