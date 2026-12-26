# Requirements check

The course brief's final checklist for Mini Project 3, item by item, against this repository.
Reported run: `results/run-004/`. "Met" means the evidence is in the repository.

## PDF parsing and chunking

| Item | Status | Evidence |
| --- | --- | --- |
| PDF dataset used consistently | Met, customized | *Bonsai BIM for Blender* v1.4 as one PDF (course customization rule: data changes, techniques and criteria do not); `data/bonsai-book-v1.4.pdf`, same file in every run (SHA-256 in each `manifest.json`) |
| Text extracted with at least one library | Met | pdfplumber and PyMuPDF compared (`results/parser_comparison.json`); PyMuPDF used |
| At least 3 chunking strategies | Met | fixed-size, sentence-based, semantic; plus structure-aware (`src/mp3/chunking.py`) |
| At least 4 chunking configurations | Met | 5 (`results/run-004/chunk_stats.json`) |
| Chunks carry metadata | Met | page, method, size parameters, parser, id, offsets, heading path, part (`runs/` chunk files; `schemas.Chunk`) |
| Reasonable boundaries | Met | 0 mid-word splits in every configuration; 89% / 83% of sentence / semantic chunks end at a sentence |

## Embedding and vector storage

| Item | Status | Evidence |
| --- | --- | --- |
| At least 2 embedding models | Met | text-embedding-3-small, text-embedding-3-large |
| Batched embeddings | Met | batches of 128 over a thread pool (`embeddings.OpenAIEmbedder`) |
| Embeddings cached to disk | Met | `EmbeddingCache`, by model and text hash; re-runs embed nothing (`embedding_calls.json` history) |
| FAISS stores and retrieves | Met | `vectorstore.FaissStore`, CRUD tested (`tests/test_retrieval.py::test_faiss_crud`) |
| Configurable top-K | Met | `retrieval.k_values` (1, 3, 5, 10, 20) |

## Retrieval

| Item | Status | Evidence |
| --- | --- | --- |
| BM25 | Met | rank-bm25 (`retrieval.BM25Retriever`) |
| Vector search | Met | FAISS (`retrieval.VectorRetriever`) |
| Hybrid with score normalisation | Met | min-max to 0–1 then alpha 0.7; reciprocal rank fusion also tried |
| Normalisation tested | Met | `tests/test_retrieval.py` (range, alpha 0 and 1 reduce to BM25 and vector), `tests/test_loop.py` (RRF) |
| Ranked results with scores | Met | every retriever returns (chunk id, score) best first |

## Synthetic QA generation

| Item | Status | Evidence |
| --- | --- | --- |
| A QA set per chunking configuration | Met | `results/run-004/qa/` (5 sets), checked against their own chunk ids (`qa.validate_qa_set`) |
| Instructor, aligned with chunk ids | Met | `qa.GeneratedQA` echoes the chunk id; a mismatch is dropped and counted |
| At least 20 per configuration | Met | 100 (50 tune, 50 held-out); a set under 20 is never saved |
| Valid chunk ids | Met | every set validated before use |
| Quality spot-checked | Met | `docs/QA-SPOTCHECK.md`: 5 per configuration from the tune half, reviewed by Chad on 2026-12-26: 24 ok, 1 unclear, none too easy or from the wrong source (`results/run-004/qa_review_chad.json`). The ground-truth labels were also spot-checked twice by Chad (`results/run-004/labels/`) |

## Evaluation engine

| Item | Status | Evidence |
| --- | --- | --- |
| Recall@K, Precision@K, MRR, MAP, NDCG@K | Met | `metrics.py` |
| Checked against manual calculations | Met | `tests/test_metrics.py` (worked by hand, incl. alternatives) |

## Grid search and results

| Item | Status | Evidence |
| --- | --- | --- |
| At least 12 configurations | Met | 25 in the grid + 5 single changes (`experiments_tune.json`, `report_card.json`) |
| Best configuration MRR ≥ 0.85 | Met | held-out MRR 0.932 (`heldout.json`) |
| Best configuration Recall@5 ≥ 0.90 | Met | held-out Recall@5 1.000; MAP 0.932 (≥ 0.80) and NDCG@5 0.949 (≥ 0.85) also met |
| Rich tables | Met | grid, report card and held-out row printed with Rich |
| Results as JSON validated with Pydantic | Met | `schemas.ExperimentResult`, `loop.Scored` |
| Best configuration saved separately | Met | `results/run-004/best_config.json` |

## Reranking

| Item | Status | Evidence |
| --- | --- | --- |
| Cohere reranking integrated | Integrated, not run | `rerank.CohereReranker` (`[rerank] kind = "cohere"`); no Cohere key used. The brief allows any open-source reranker |
| With / without on the best configuration | Met | two open-source cross-encoders on the tune half (`report_card.json`, steps 5 and 6) |
| Delta in MRR, Recall@K, MAP documented | Met | report card and README (MRR −0.059 and −0.018; both dropped) |

## Visualizations

| Item | Status | Evidence |
| --- | --- | --- |
| The six charts, Matplotlib / Seaborn | Met | `results/run-004/visualizations/` (tune-half grid), targets drawn on each |

## Iteration logs

| Item | Status | Evidence |
| --- | --- | --- |
| Structured log, at least 4 entries | Met | `ITERATION_LOG.md`, 14 entries in the brief's format |

## Code quality and testing

| Item | Status | Evidence |
| --- | --- | --- |
| Modular: parsing, chunking, embedding, retrieval, evaluation | Met | one module each (`src/mp3/`) |
| Pydantic configuration | Met | `config.Settings` from `config.toml` |
| API error handling | Met | retries with backoff for rate limits, timeouts and server errors; a rejected key stops at the first call |
| Unit tests for metrics | Met | `tests/test_metrics.py` |
| Integration test, one configuration end to end | Met | `tests/test_pipeline.py` (parse, chunk, QA, embed, grid, loop, held-out, charts) |

## Outside the checklist

| Item | Status |
| --- | --- |
| Demo video (90–180 s, the course's mini-project submission) | Open |
| Code licence | Done: all rights reserved (`LICENSE`); the book's material keeps its own licences |
| Public repository after the publish check | Open (private until `/aia-publish-check` passes) |
