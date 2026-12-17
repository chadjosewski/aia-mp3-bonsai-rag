# MP3: retrieval grid over the Bonsai book

Mini Project 3 of the newline AI Accelerator (P2-02): a RAG retrieval pipeline over one PDF, with a
grid of chunking × embedding × retrieval setups, each scored on its own synthetic QA set, then
improved one change at a time and reported on a held-out half it was never tuned on.

The PDF is *Bonsai BIM for Blender* v1.4, Chad Josewski's open-source book on Bonsai (the
openBIM/IFC add-on for Blender): its curated chapters and its Reference. This is the retrieval step
of the Bonsai help chatbot: curated corpus and Q&A (MP1), chunking and retrieval tuned on it (MP3),
a modular RAG system with a UI (MP4).

## Result

**Every target is met on the held-out half** (run-004, 50 questions the setup was never tuned on,
run once):

| Metric | Target | Held-out result |
| --- | --- | --- |
| MRR | ≥ 0.85 | **0.932** |
| Recall@5 | ≥ 0.90 | **1.000** |
| MAP | ≥ 0.80 | **0.932** |
| NDCG@5 | ≥ 0.85 | **0.949** |
| Configurations tested | ≥ 12 | 25 in the grid, plus 5 changes |
| Chunking strategies / configurations | ≥ 3 / ≥ 4 | 4 / 5 |
| Embedding models | ≥ 2 | text-embedding-3-small, text-embedding-3-large |
| QA per chunking configuration | ≥ 20 | 100 (50 tune, 50 held-out) |

**Best configuration:** `embed-3-large_semantic_300_hybrid` (semantic chunks of up to 300 tokens,
text-embedding-3-large, hybrid BM25 + vector with min-max normalisation, alpha 0.7), no reranker,
2.7 ms per search. Chapters slice (29 questions) MRR 0.917, Reference slice (21) MRR 0.952, both
Recall@5 1.00. Precision@5 is 0.200, the ceiling with one relevant passage found per question.

The same rankings scored with **only the source chunk** as relevant (no judge, no alternatives)
give MRR 0.821, Recall@5 0.960 on the held-out half; see Ground truth below for why that
understates retrieval on this book.

Files: `results/run-004/heldout.json` (the reported row), `report_card.json`,
`experiments_tune.json`, `best_config.json`, `rankings/` (each setup's top 20 per question),
`visualizations/` (the six charts, from the tune-half grid).

## How the result was reached

Four runs, all kept in `results/` and logged in `ITERATION_LOG.md` (14 iterations).

| Run | What changed | Outcome |
| --- | --- | --- |
| run-001 | First grid, 30 questions per configuration | All targets met, but the question sampler took the first 30 valid of 48, so every question came from the front 71% of the book. Not reported |
| run-002 | One question per stratum of the book | MRR 0.805: the Reference, now tested in proportion, was missed |
| run-003 | The course search guide's loop: tune / held-out halves (30 each), one change at a time | **Round 1:** held-out MRR 0.807, NDCG@5 0.823 (missed); Recall@5 0.900, MAP 0.807 (met) |
| run-004 | Fresh questions (100 per configuration), judged ground truth, blind spot checks | **Round 2:** every target met on the held-out half |

Round 1's held-out row missed two targets and is recorded as such. Its diagnosis, on the tune half
only, found two causes: correct answers scored as misses (below), and 30-question halves too noisy
to tell setups apart.

### The loop (run-004)

Following the Unit 13 guide *Build and measure a search system (RAG)*: every decision on the tune
half; one change at a time from the best grid setup of the brief's chunkers, kept only if MRR rises
with Recall@5 at or above 0.90 (the brief's keep rule, D-PLAN.110); the held-out half run once.

| Step (tune half) | Recall@5 | MRR | NDCG@5 | ms / search | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 Grid best: `embed-3-large_semantic_300_hybrid` | 0.980 | 0.898 | 0.919 | 2.7 | baseline |
| 2 Structure-aware chunking (cut at the PDF's headings) | 0.960 | 0.898 | 0.910 | 3.1 | dropped |
| 3 Context line ("From: chapter > section") | 0.980 | 0.898 | 0.919 | 3.1 | dropped (no gain) |
| 4 Hybrid with reciprocal rank fusion | 0.980 | 0.891 | 0.913 | 3.2 | dropped |
| 5 Reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.980 | 0.839 | 0.875 | 215 | dropped |
| 6 Reranker `BAAI/bge-reranker-base` | 0.960 | 0.880 | 0.898 | 1,322 | dropped |

13 of the 25 grid setups meet all four targets on the tune half. Over all 100 questions the final
setup is also the best row of the card (MRR 0.915, Recall@5 0.990).

### Ground truth

The book states many facts in more than one place: a chapter explains a panel, the Reference
describes the same panel, and the operator index repeats each button's tooltip. A question
generated from one of them is answered by the others, and one-relevant-chunk scoring counts those
hits as misses. The brief names multi-chunk relevance as the better approach; the course guide
lists such passages as alternatives ("either one counts as found"). A question's relevant chunks
are therefore (D-PLAN.108, .111, .112):

1. the chunk it was generated from;
2. every chunk of the same configuration containing its evidence quote word for word;
3. every chunk in a fixed pool that an LLM judge finds answers it on its own.

They are scored as alternatives: any one counts. The pool was fixed before any decision: per
question, the chunks the five grid setups of its configuration rank above the source, or in their
top 10. The judge (GPT-5.4 mini, `prompts/judge_v2.md`) is blind to which candidate is the source,
which is shuffled in as a control. A chunk outside the pool counts as not relevant (pooling bias).

The labels were checked by hand before the loop ran:

| Blind spot check (20 pairs each) | Agreement | Kappa | Disagreements |
| --- | --- | --- | --- |
| `judge_v1` vs Chad | 0.80 | 0.60 | 4, all the judge saying yes where Chad did not |
| `judge_v2` (stricter) vs Chad, 20 new pairs | 0.90 | 0.80 | 2, both the judge saying yes |
| Qwen3.6-35B-A3B (local) vs Chad, same 20 | 0.90 | 0.80 | the same 2 rows |
| Qwen3.6-35B-A3B vs `judge_v2` | 1.00 | 1.00 | none |

The remaining judge error leans toward crediting a passage (2 of Chad's 12 not-yes pairs), which
is why every result also reports the one-chunk score. Labels are LLM-assisted, as the course allows
(D-PLAN.70). Files: `results/run-004/labels/`.

## Data

| | |
| --- | --- |
| Source | *Bonsai BIM for Blender*, [chadjosewski/bonsai-book](https://github.com/chadjosewski/bonsai-book), tag `v1.4`, commit `910f455` (2026-12-13) |
| Chapters | 523 curated sections, 104,943 words, cut by MP1's curation method with Chad's review carried over (`data/curation-bonsai-book-v1.4/`) |
| Reference | 277 panel-level sections, 108,648 words, cut by `mp3.reference` (screenshots, page furniture and links removed; generated "Buttons and settings" snippets inlined) |
| PDF | `data/bonsai-book-v1.4.pdf`, 674 pages, built by `mp3 build-pdf` |
| Licences | Book text CC BY-SA 4.0; code samples GPL-3.0; the Reference's settings tables quote Bonsai's source and are GPL-3.0-or-later. The PDF carries the same licences (notice on its first page) |

The data source is a customization under the course's rule (topic and data change; libraries,
techniques and criteria do not). Parser choice: both pdfplumber and PyMuPDF recover 99.9% of the
source's words; PyMuPDF keeps word order better (word-trigram overlap 0.924 against 0.787, mostly
in tables), so every configuration uses PyMuPDF (`results/parser_comparison.json`).

| Chunking configuration | Chunks | Avg chars | Mid-word splits | Ends at a sentence |
| --- | ---: | ---: | ---: | ---: |
| fixed 256 / overlap 50 | 5,635 | 252 | 0 | 7% |
| fixed 512 / overlap 100 | 2,818 | 508 | 0 | 7% |
| sentence 5 / overlap 1 | 2,360 | 612 | 0 | 89% |
| semantic ≤ 300 tokens | 1,339 | 866 | 0 | 83% |
| structured (headings) ≤ 800 chars | 1,905 | 608 | 0 | 72% |

## Quickstart

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/), an OpenAI API key.

```bash
uv sync --extra rerank
uv run pytest                                  # offline: 45 tests (metrics by hand, chunkers, retrieval, QA rules, judge, loop, end to end)
cp config.example.toml config.toml             # [llm] model is gpt-5.4-mini in the reported run
export OPENAI_API_KEY=...                      # PowerShell: $env:OPENAI_API_KEY = "..."; never written to the repository

uv run mp3 compare-parsers                     # pdfplumber vs PyMuPDF
uv run mp3 chunk     --run run-005             # chunk and check boundaries
uv run mp3 qa        --run run-005             # 100 questions per configuration, in two halves
uv run mp3 label     --run run-005             # fixed pool + judge labels
uv run mp3 spotcheck --run run-005             # a blind 20-pair sheet for a human; --score <csv> to score it
uv run mp3 loop      --run run-005             # tune-half grid and the one-change-at-a-time report card
uv run mp3 heldout   --run run-005             # the held-out half, once (refused a second time unless --force, which is recorded)
uv run mp3 charts    --run run-005             # the six charts, in visualizations/
```

Each step saves under `runs/<run-id>/` and reuses it, so a run can stop and resume and the
evaluation code can change without new API calls. A run id is tied to its settings (PDF, parser,
models, chunking, question sampler); changing any of them needs a new run id.

## How it works

| Stage | Module | What it does |
| --- | --- | --- |
| Parse | `parse.py` | pdfplumber and PyMuPDF behind one interface, with a quality comparison; headings found from PyMuPDF font sizes |
| Chunk | `chunking.py` | fixed-size (never splits a word), sentence-based (N sentences, sentence overlap), semantic (sentences grouped by lexical cohesion, ≤ max tokens), structured (one chunk per section, cut at headings). Every chunk keeps exact character offsets, its page, its heading path and its part (chapters / Reference) |
| Embed | `embeddings.py` | OpenAI embeddings in batches of 128 over a thread pool, with retries and backoff; cached on disk by model and text hash |
| Store | `vectorstore.py` | FAISS flat inner-product index (exact cosine) with add, get, search, update, delete, save and load by chunk id |
| Retrieve | `retrieval.py` | BM25 (rank-bm25), vector (FAISS), hybrid by min-max normalisation (alpha) or reciprocal rank fusion; optional context line |
| QA | `qa.py` | One question per stratum of the book, per configuration, generated with Instructor; rules checked in code (chunk id echoed, evidence quote in the chunk, no copied 6-word run, no "this passage"); every drop counted |
| Judge | `judge.py`, `spotcheck.py` | Fixed pool, blind LLM judge, resumable labels; blind human spot-check sheet and its score |
| Evaluate | `metrics.py` | Recall@K, Precision@K, MRR, MAP, NDCG@K for K = 1, 3, 5, 10, 20; relevant chunks as alternatives |
| Loop | `loop.py` | Tune-half grid, one-change report card, held-out once, slices, saved top 20 |
| Rerank | `rerank.py` | Open-source cross-encoders; Cohere Rerank behind the same interface (`[rerank] kind = "cohere"`) |
| Charts | `charts.py` | The six charts, with the targets drawn |

## Limits and findings

- **Judged labels.** The ground truth relies on an LLM judge checked against 20 + 20 of Chad's blind
  labels (agreement 0.90, kappa 0.80 for the judge used) and leans slightly toward crediting a
  passage. The one-chunk score (held-out MRR 0.821) is the lower bound with no judge.
- **Pooling.** Chunks outside the pool are not judged and count as not relevant.
- **Per-configuration question sets.** As the brief requires, each chunking configuration has its
  own questions, so comparisons between chunkers include a different question mix (the share of
  Reference questions varies); the chapter and Reference slices are reported for that reason.
- **Rerankers.** Both open-source cross-encoders lowered MRR on this book's tables; Cohere Rerank is
  integrated but was not run (no key). Only the open-source comparison is measured.
- **The heading and context-line changes** tied on MRR in round 2 and lost in round 1; the guide's
  example found them its largest gains. On this book the semantic chunker already keeps sections
  together.
- **Cost.** QA generation and judging used GPT-5.4 mini; embeddings text-embedding-3-small and -large.
  The actual spend is on the OpenAI dashboard and is not recorded here.

## Repository layout

```
data/                     the PDF and the curated v1.4 sections it is built from
prompts/                  qa_v1, judge_v1, judge_v2 (versioned; never edited once a run used them)
src/mp3/                  the pipeline
tests/                    45 tests, offline
results/run-00N/          each run's exported results (run-004 is the reported one)
docs/                     requirements check, QA spot-check sheet
ITERATION_LOG.md          every change, with hypothesis, result and decision
config.example.toml       settings; copy to config.toml
```
