"""PDF text extraction behind one interface, with two libraries (pdfplumber, PyMuPDF) and a comparison.

The run uses one parser for every configuration (the brief: switching parsers changes the chunks
and invalidates comparisons); the comparison only decides which one.
"""

from __future__ import annotations

from collections import Counter
import re
import unicodedata
from pathlib import Path

from .schemas import Page, ParserName

PAGE_SEP = "\n\n"
_FOOTER_NUM = re.compile(r"\n?\s*\d{1,4}\s*$")  # the page number printed at the foot of each page


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # folds ligatures such as "fi"
    text = text.replace("­", "")  # soft hyphens
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = _FOOTER_NUM.sub("", text.rstrip())
    return text.strip()


def extract_pdfplumber(path: Path) -> list[str]:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return [_clean(p.extract_text() or "") for p in pdf.pages]


def extract_pymupdf(path: Path) -> list[str]:
    import pymupdf

    with pymupdf.open(path) as doc:
        return [_clean(p.get_text("text") or "") for p in doc]


EXTRACTORS = {"pdfplumber": extract_pdfplumber, "pymupdf": extract_pymupdf}


def parse_pdf(path: Path, parser: ParserName = "pdfplumber") -> tuple[str, list[Page]]:
    """Return the joined document text and its pages with character offsets into it."""
    texts = EXTRACTORS[parser](Path(path))
    pages, parts, pos = [], [], 0
    for i, t in enumerate(texts, start=1):
        if not t:
            continue
        pages.append(Page(number=i, text=t, start_char=pos))
        parts.append(t)
        pos += len(t) + len(PAGE_SEP)
    return PAGE_SEP.join(parts), pages


def page_for_offset(pages: list[Page], offset: int) -> int:
    """1-based page number holding a character offset of the joined text."""
    lo, hi = 0, len(pages) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if pages[mid].start_char <= offset:
            lo = mid
        else:
            hi = mid - 1
    return pages[lo].number


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _multiset_recall(ref: list[str], got: list[str]) -> float:
    """Share of the source's words (with multiplicity) that the extraction contains."""
    r, g = Counter(ref), Counter(got)
    return sum(min(c, g[w]) for w, c in r.items()) / max(1, sum(r.values()))


def _trigram_jaccard(ref: list[str], got: list[str]) -> float:
    """Word-order check: overlap of word trigrams (glued or split words and reordering lower it)."""
    a = {tuple(ref[i : i + 3]) for i in range(len(ref) - 2)}
    b = {tuple(got[i : i + 3]) for i in range(len(got) - 2)}
    return len(a & b) / max(1, len(a | b))


def compare_parsers(path: Path, reference_text: str | None = None) -> list[dict]:
    """Quality figures per parser: size, broken words, and agreement with the source text if given."""
    rows = []
    for name, fn in EXTRACTORS.items():
        pages = fn(Path(path))
        text = PAGE_SEP.join(pages)
        words = _words(text)
        row = {
            "parser": name,
            "pages_with_text": sum(1 for p in pages if p),
            "chars": len(text),
            "words": len(words),
            "hyphen_breaks": len(re.findall(r"\w-\n\w", text)),
            "cid_glyphs": text.count("(cid:"),
            "replacement_chars": text.count("�"),
            "glued_words": len(re.findall(r"[a-z]{3,}[A-Z][a-z]{2,}", text)),
        }
        if reference_text is not None:
            ref = _words(reference_text)
            row["word_recall_vs_source"] = round(_multiset_recall(ref, words), 4)
            row["trigram_jaccard_vs_source"] = round(_trigram_jaccard(ref, words), 4)
        rows.append(row)
    return rows
