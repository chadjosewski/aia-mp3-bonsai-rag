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

**Correction to iteration 2:** with tiktoken (the run's token counter) the semantic chunker gives
1,339 chunks (avg 866 chars, 83% ending at a sentence), not the 1,304 of the offline estimate.

### Iteration 3: first full grid (run-001)
- **Date**: 2026-12-16
- **Change**: First complete run. QA: `gpt-5.4-mini`, prompt `qa_v1`, 30 questions per chunking
  configuration; embeddings `text-embedding-3-small` and `-large`; hybrid alpha 0.7; reranker
  `cross-encoder/ms-marco-MiniLM-L-6-v2` on the first-stage top 20. Results kept in `results/run-001/`.
- **Hypothesis**: Small fixed chunks with hybrid retrieval do best, as in the brief's reference.
- **Result**: All four targets met by `embed-3-large_fixed_256_50_hybrid`: MRR 0.939, Recall@5
  0.967, MAP 0.939, NDCG@5 0.942. Three of 20 experiments clear MRR 0.85 besides it
  (`bm25_fixed_256_50` 0.905, `embed-3-small_semantic_300_hybrid` 0.896,
  `embed-3-small_fixed_256_50_hybrid` 0.882). Reranking: MRR +0.013 and Recall@1 +0.033 (0.900 to
  0.933), Recall@5 unchanged, 53 ms per query. QA drops (all four sets): copied chunk phrase 11,
  evidence not in chunk 13, chunk id mismatch 1.
- **Flaw found in review**: the sampler drew 48 candidates spread over the book but kept the first
  30 that passed, so every question came from the front of the book: in fixed 256/50 the last
  question is chunk 3,979 of 5,635, and only 8 of 30 questions come from the Reference (47% of
  the chunks). The last part of the Reference, where near-identical entries are most likely, was
  never tested. The figures over-represent the chapters.
- **Decision**: Do not report run-001 as the result. Fix the sampler (one question per stratum of
  the book, up to four candidates tried within a stratum) and re-run as run-002 with every other
  setting unchanged. The run manifest now records the sampler, so run-001 cannot be resumed with
  the new one.
- **Next step**: run-002.
