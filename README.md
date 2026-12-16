# MP3: retrieval grid over the Bonsai book

Mini Project 3 of the newline AI Accelerator (P2-02): a RAG retrieval pipeline over one PDF, with a
systematic grid of chunking × embedding × retrieval configurations, each scored on its own
synthetic QA set, plus a with/without reranking comparison on the best configuration.

The PDF is *Bonsai BIM for Blender* v1.4, Chad Josewski's open-source book on Bonsai (the
openBIM/IFC add-on for Blender): its curated chapters and its Reference. This continues the path
of the Bonsai help chatbot: curated corpus and Q&A (MP1), chunking and retrieval tuned on it
(MP3), a modular RAG system with a UI (MP4).

## Status

**Built and tested offline; not yet run.** The grid has not been run against the OpenAI API, so
no retrieval figures exist yet. Every target below is open until the run reports it.

| Target (course brief) | Required | Result |
| --- | --- | --- |
| MRR, best configuration | ≥ 0.85 | not yet run |
| Recall@5, best configuration | ≥ 0.90 | not yet run |
| MAP, best configuration | ≥ 0.80 | not yet run |
| NDCG@5, best configuration | ≥ 0.85 | not yet run |
| Configurations tested | ≥ 12 | 20 planned (4 BM25, 8 vector, 8 hybrid) |
| Chunking strategies / configurations | ≥ 3 / ≥ 4 | 3 / 4 |
| Embedding models | ≥ 2 | text-embedding-3-small, text-embedding-3-large |
| QA per chunking configuration | ≥ 20 | 30 planned |

## Data

| | |
| --- | --- |
| Source | *Bonsai BIM for Blender*, [chadjosewski/bonsai-book](https://github.com/chadjosewski/bonsai-book), tag `v1.4`, commit `910f455` (2026-12-13) |
| Chapters | 523 curated sections, 104,943 words, cut by MP1's curation method with Chad's review carried over (`data/curation-bonsai-book-v1.4/`) |
| Reference | 277 panel-level sections, 108,648 words, cut by `mp3.reference` (screenshots, page furniture and links removed; generated "Buttons and settings" snippets inlined) |
| PDF | `data/bonsai-book-v1.4.pdf`, 674 pages, built by `mp3 build-pdf` |
| Licences | Book text CC BY-SA 4.0; code samples GPL-3.0; the Reference's settings tables quote Bonsai's source and are GPL-3.0-or-later. The PDF carries the same licences (notice on its first page). |

The PDF is a derivative of the book, so it is committed with its notice; the book itself is not
edited from this repository.

## Quickstart

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/), an OpenAI API key.

```bash
uv sync
uv run pytest                                  # offline: metrics, chunkers, retrieval, QA rules, one end-to-end run
cp config.example.toml config.toml             # then set [llm] model
export OPENAI_API_KEY=...                      # never written to the repository

uv run mp3 compare-parsers                     # Step 1a: pdfplumber vs PyMuPDF
uv run mp3 chunk  --run run-001                # Step 1b: chunk and check boundaries
uv run mp3 qa     --run run-001                # Step 2: synthetic QA per chunking configuration (LLM calls)
uv run mp3 grid   --run run-001                # Steps 3-4: embed (cached), retrieve, score, best configuration
uv run mp3 rerank --run run-001                # reranking with and without, on the best configuration
uv run mp3 charts --run run-001                # the six charts, in visualizations/
```

Each step saves its output under `runs/<run-id>/` and reuses it, so a run can be stopped and
resumed and the evaluation code can change without new API calls. A run id is tied to its
settings: changing the PDF, parser, models or chunking needs a new run id.

The reranker defaults to the open-source cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`
(`uv sync --extra rerank`); the brief allows any open-source reranker in place of Cohere. Set
`[rerank] kind = "cohere"` and `COHERE_API_KEY` to use Cohere (`--extra cohere`).

## How it works

| Stage | Module | What it does |
| --- | --- | --- |
| Parse | `parse.py` | pdfplumber and PyMuPDF behind one interface, with a quality comparison; one parser per run |
| Chunk | `chunking.py` | fixed-size (never splits a word, overlap snapped to a word start), sentence-based (N sentences, sentence overlap), semantic (sentences grouped by lexical cohesion, cut at low-cohesion gaps, ≤ max tokens). Every chunk keeps exact character offsets and its page |
| Embed | `embeddings.py` | OpenAI embeddings in batches of 128 over a thread pool, with retries and backoff; cached on disk by model and text hash; L2-normalised |
| Store | `vectorstore.py` | FAISS flat inner-product index (exact cosine) with add, get, search, update, delete, save and load by chunk id |
| Retrieve | `retrieval.py` | BM25 (rank-bm25), vector (FAISS) and hybrid: both score vectors min-max normalised to 0–1 over the corpus, then `alpha * vector + (1 - alpha) * bm25`, alpha 0.7 |
| QA | `qa.py` | One QA set per chunking configuration, generated with Instructor; each question's ground truth is the chunk it came from |
| Evaluate | `metrics.py` | Recall@K, Precision@K, MRR, MAP, NDCG@K for K = 1, 3, 5, 10 |
| Grid | `grid.py` | Runs every combination, saves Pydantic-validated JSON, picks the best by MRR, prints Rich tables |
| Rerank | `rerank.py` | Reranks the first-stage top 20 of the best configuration and reports the deltas |
| Charts | `charts.py` | The six required charts, with the targets drawn on them |

### Choices that matter for the figures

- **Fair evaluation.** Questions are generated separately for each chunking configuration and
  checked to reference only that configuration's chunk ids (`validate_qa_set`).
- **QA rules are enforced in code, not left to the prompt.** An item is dropped, and counted by
  reason, if the model does not echo the chunk id, if its evidence quote is not in the chunk, if
  the question copies six or more consecutive words from the chunk (too easy, a BM25 giveaway), or
  if it refers to "this passage". The sample is spread over the whole book, one chunk per stratum.
- **BM25 does not depend on the embedding model,** so it is run once per chunking configuration:
  4 BM25 + 8 vector + 8 hybrid = 20 unique experiments, not the brief's 24 with duplicated BM25 rows.
- **Retrieval time** is the index search per query, with the query's embedding already computed
  (cached); the embedding API call is not included.
- **MAP** is scored on a ranking of depth 10; a relevant chunk not in the top 10 counts as 0.
- **One relevant chunk per question,** so Precision@5 cannot exceed 0.20 (the brief's note).

## Known risks and limits

- The Reference holds many near-identical panel entries (the operator index alone is about 19,000
  words of tables). Questions about one panel may retrieve a sibling panel with the same buttons,
  which counts as a miss under 1-to-1 ground truth. The grid measures this; the targets are not
  lowered.
- The Reference is curated by rule only; the chapters carry Chad's review from MP1.
- Overlapping fixed-size chunks share text, so the same answer can sit in a neighbouring chunk that
  is not the ground truth.

## Repository layout

```
data/                     the PDF and the curated v1.4 sections it is built from
prompts/qa_v1.md          the QA prompt (versioned; never edited once a run used it)
src/mp3/                  the pipeline
tests/                    unit tests and one offline end-to-end test
results/                  exported figures (parser comparison now; grid results after the run)
visualizations/           the six charts (after the run)
ITERATION_LOG.md          every change, with hypothesis, result and decision
config.example.toml       settings; copy to config.toml
```
