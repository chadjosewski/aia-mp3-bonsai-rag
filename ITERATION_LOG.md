# Iteration log

Format from the course brief. Model runs start only on Chad's go; figures here come from the
saved run outputs under `runs/` (exported to `results/`).

### Iteration 1: data source and parser
- **Date**: 2026-12-16
- **Change**: Data source fixed as *Bonsai BIM for Blender* v1.4 (tag `v1.4`, commit `910f455`):
  the 523 curated chapter sections (MP1's curation method, Chad's v1.3 review carried over by
  passage ID) plus the Reference, 277 panel-level sections (`mp3.reference`), rendered to one
  674-page PDF (`data/bonsai-book-v1.4.pdf`). Compared pdfplumber and PyMuPDF on it.
- **Hypothesis**: The parser that keeps the source's word order loses fewer facts at chunk
  boundaries, especially in the Reference's tables.
- **Result**: Both recover 99.9% of the source's words (multiset recall); word-trigram overlap
  with the source is 0.924 for PyMuPDF and 0.787 for pdfplumber (`results/parser_comparison.json`).
  No CID glyphs or replacement characters in either.
- **Decision**: Keep PyMuPDF for every configuration (the brief: one parser throughout).
- **Next step**: Chunk with the four configurations and check boundaries (Step 1).

### Iteration 2: chunking (Step 1)
- **Date**: 2026-12-16
- **Change**: Four configurations on the PyMuPDF text, spaCy sentence boundaries.
- **Result** (offline check; the semantic counts used an approximate token counter and are
  re-taken with tiktoken in the run):

| Config | Chunks | Avg chars | Mid-word splits | Ends at a sentence |
| --- | ---: | ---: | ---: | ---: |
| fixed 256 / 50 | 5,635 | 252 | 0 | 7% |
| fixed 512 / 100 | 2,818 | 508 | 0 | 7% |
| sentence 5 / 1 | 2,360 | 612 | 0 | 89% |
| semantic ≤ 300 tokens | 1,304 | 889 | 0 | 84% |

- **Decision**: Keep all four. Every configuration has well over 100 chunks and under 10,000
  (a flat FAISS index is enough).
- **Next step**: Generate 30 questions per configuration (Step 2), on Chad's go.
