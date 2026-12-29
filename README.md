# Bonsai book retrieval: which search settings find the right evidence?

**Status (2026-12-26):** the pipeline runs end to end: PDF parsing, chunking, embedding, FAISS
storage, BM25, vector and hybrid retrieval, synthetic QA, judged ground truth, the grid, the
one-change-at-a-time loop, the held-out run and the charts. Four runs are kept; `run-004` is the
run the project reports. **Every target is met on its held-out half**, 50 questions the
setup was never tuned on, run once. Chad's quality review of 25 sample questions is done
([`docs/QA-SPOTCHECK.md`](docs/QA-SPOTCHECK.md): 24 ok, 1 unclear). Still open: the demo video.
[`docs/REQUIREMENTS-CHECK.md`](docs/REQUIREMENTS-CHECK.md) checks each item of the project's
final checklist, with evidence.

This project measures search over *Bonsai BIM for Blender* v1.4, Chad Josewski's open-source book
on Bonsai, the openBIM/IFC add-on for Blender. The pipeline turns the book into one PDF, cuts it into chunks five ways, embeds the
chunks with two OpenAI models, retrieves with BM25, vectors and a hybrid of both, and scores every
setup on its own synthetic questions. It is the retrieval step of a Bonsai help assistant: the
curated corpus and question method come from the earlier [Bonsai help Q&A](https://github.com/chadjosewski/aia-mp1-bonsai-qa)
project, and a question-answering system with cited sources is built on this retrieval next.

## At a glance

| | |
| --- | --- |
| **Problem** | Find which parsing, chunking, embedding and search settings put the passage that answers a question first, on a 674-page technical book |
| **Status** | Complete (December 26, 2026). A benchmark pipeline run locally, not a deployed service |
| **Stack** | Python, PyMuPDF, spaCy, OpenAI embeddings (`text-embedding-3-small` and `-large`), FAISS, BM25, sentence-transformers re-rankers |
| **Evaluation** | 100 generated questions per chunking setup: a tune half for every decision, a held-out half run once; relevance labelled by an LLM judge checked blind against a human (18 of 20, kappa 0.80) |
| **Result** | Held-out MRR 0.932, Recall@5 1.000, MAP 0.932, NDCG@5 0.949, at 2.7 ms per search; semantic chunks with hybrid keyword and vector search, no re-ranker |
| **More** | Project page with charts: <https://aia-portfolio.cjosewski.workers.dev/projects/bonsai-rag> · write-up: <https://aia-portfolio.cjosewski.workers.dev/posts/retrieval-benchmark> |

## Results (`run-004`)

Best configuration: **`embed-3-large_semantic_300_hybrid`**: semantic chunks of up to 300 tokens,
`text-embedding-3-large`, hybrid BM25 + vector with min-max normalisation and alpha 0.7, no
reranker. Everything below comes from `results/run-004/`.

| Measure | Result | Target |
| --- | --- | --- |
| MRR, held-out half | **0.932** | 0.85 or more |
| Recall@5, held-out half | **1.000** | 0.90 or more |
| MAP, held-out half | **0.932** | 0.80 or more |
| NDCG@5, held-out half | **0.949** | 0.85 or more |
| Precision@5, held-out half | 0.200 (the ceiling when one relevant passage is found per question) | |
| Search time | 2.7 ms per question | |
| Configurations tested | 25 in the grid, plus 5 single changes | 12 or more |
| Chunking strategies / configurations | 4 / 5 | 3 / 4 or more |
| Embedding models | `text-embedding-3-small`, `text-embedding-3-large` | 2 or more |
| Questions per chunking configuration | 100 (50 tune, 50 held-out) | 20 or more |
| Question quality, Chad's review of 5 per configuration | 24 of 25 ok, 1 unclear; none too easy or from the wrong source | 5 per configuration checked |

By part of the book (held-out half): chapters, 29 questions, MRR 0.917; Reference, 21 questions,
MRR 0.952; Recall@5 1.00 on both. Over all 100 questions the same setup is still the best row
(MRR 0.915, Recall@5 0.990).

**The lower bound.** The same rankings scored with only the question's source chunk counted as
relevant, with no judge and no alternatives, give MRR 0.821 and Recall@5 0.960 on the held-out
half. Why that understates retrieval on this book is under [Ground truth](#ground-truth-and-the-judge).

**Round 1 missed and stays on record.** `run-003`'s held-out half gave Recall@5 0.900, MRR 0.807,
MAP 0.807 and NDCG@5 0.823 (MRR and NDCG@5 missed). Its diagnosis, on the tune half only, led to
round 2 (`run-004`).

Files: `heldout.json` (the reported row), `report_card.json` (the loop), `experiments_tune.json`
(the grid), `best_config.json`, `grid_tune_slices.json`, `rankings/` (each setup's top 20 for every
question), `labels/` (judge labels and both spot checks), `qa/` (the five question sets).

### The grid (tune half)

Mean MRR over the grid's setups, by retrieval method and model:

| Retrieval | `text-embedding-3-small` | `text-embedding-3-large` | No embeddings |
| --- | --- | --- | --- |
| BM25 | | | 0.826 |
| Vector | 0.753 | 0.811 | |
| Hybrid (alpha 0.7) | 0.875 | 0.880 | |

By chunker: fixed-size 0.812 (both sizes), sentence 0.818, structured 0.847, semantic 0.857.
13 of the 25 setups meet all four targets on the tune half.

### The evaluation in charts (`run-004`, tune half)

Each chart draws the targets.

| | |
| --- | --- |
| ![MRR by experiment](visualizations/01_mrr_by_experiment.png) | ![Recall against precision](visualizations/02_recall_vs_precision.png) |
| ![Chunking by embedding model](visualizations/03_chunking_embedding_heatmap.png) | ![Retrieval methods](visualizations/04_retrieval_methods.png) |
| ![Correlation between metrics](visualizations/05_metric_correlation.png) | ![Search time against quality](visualizations/06_time_vs_quality.png) |

The charts are in `visualizations/` and `results/run-004/visualizations/`; `run-003`'s are in
`results/run-003/visualizations/`.

**Stack.** Python 3.11+, Pydantic, Instructor, PyMuPDF and pdfplumber, spaCy, tiktoken, OpenAI
embeddings, FAISS, rank-bm25, sentence-transformers cross-encoders, Pandas, Matplotlib and
Seaborn, Rich. Questions and judge labels come from GPT-5.4 mini
(`gpt-5.4-mini`).

## The loop

A build-and-measure method for search systems: every decision on the tune
half; one change at a time from the best grid setup, kept only if MRR rises with Recall@5 at 0.90
or more (the keep rule: MRR first); the held-out half run once, and the code refuses a
second run unless forced, which is recorded.

| Step (tune half) | Recall@5 | MRR | NDCG@5 | ms / search | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 Grid best: `embed-3-large_semantic_300_hybrid` | 0.980 | 0.898 | 0.919 | 2.7 | baseline |
| 2 Structure-aware chunking (cut at the PDF's headings) | 0.960 | 0.898 | 0.910 | 3.1 | dropped |
| 3 Context line ("From: chapter > section") | 0.980 | 0.898 | 0.919 | 3.1 | dropped, no gain |
| 4 Hybrid by reciprocal rank fusion | 0.980 | 0.891 | 0.913 | 3.2 | dropped |
| 5 Reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` | 0.980 | 0.839 | 0.875 | 215 | dropped (MRR −0.059) |
| 6 Reranker `BAAI/bge-reranker-base` | 0.960 | 0.880 | 0.898 | 1,322 | dropped (MRR −0.018) |

No change beat the baseline, so the held-out half was run on the baseline.

## Ground truth and the judge

The book says many things more than once: a chapter explains a panel, the Reference describes the
same panel, and the operator index repeats each button's tooltip. A question written from one of
them is answered by the others, and scoring with one relevant chunk counts those hits as misses.
Multi-chunk relevance is the better approach here: such passages count as alternatives. A question's relevant chunks are therefore:

1. the chunk it was generated from;
2. every chunk of the same configuration that holds its evidence quote word for word;
3. every chunk in a fixed pool that the LLM judge finds answers the question on its own.

Any one of them counts as found. The pool was fixed before any decision: for each question, the
chunks its configuration's five grid setups rank above the source or in their top 10. The judge
(`prompts/judge_v2.md`) does not know which candidate is the source, which is shuffled in as a
control. Chunks outside the pool are not judged and count as not relevant.

The labels were checked by hand, blind, before the loop ran:

| Spot check (20 pairs each) | Agreement | Kappa | Disagreements |
| --- | --- | --- | --- |
| `judge_v1` against Chad | 0.80 | 0.60 | 4, all the judge saying yes where Chad did not |
| `judge_v2` (stricter) against Chad, 20 new pairs | **0.90** | **0.80** | 2, both the judge saying yes |
| Qwen3.6-35B-A3B (local) against Chad, same 20 | 0.90 | 0.80 | the same 2 rows |
| Qwen3.6-35B-A3B against `judge_v2` | 1.00 | 1.00 | none |

`judge_v2` was written after the first check showed the judge too lenient; the second check is on
new pairs. A smaller model from another family, run locally, made the same yes/not-yes call on
every pair. The judge that remains still leans toward crediting a passage (2 of Chad's 12
not-yes pairs), which is why the one-chunk lower bound is reported beside every result. Labels are
LLM-assisted.

## What changed between runs

Fourteen iterations are logged in [ITERATION_LOG.md](ITERATION_LOG.md), each with its change,
hypothesis, result, decision and next step. In short:

1. **Data and parser.** The book's v1.4 chapters (523 sections) and Reference (277 sections) as one
   674-page PDF. PyMuPDF kept the source's word order better than pdfplumber (word-trigram overlap
   0.924 against 0.787), so it parses every configuration.
2. **Chunking.** Four configurations, then a fifth (structured) for the loop; no chunk splits a
   word.
3. **First grid (`run-001`).** Every target met, but the sampler took the first 30 valid questions,
   all from the front 71 % of the book. Not reported.
4. **Even coverage (`run-002`).** One question per stratum of the book. Best MRR fell to 0.805:
   the Reference, now tested in proportion, was being missed.
5. **Evidence-match ground truth.** The misses were mostly the book saying the same thing twice;
   chunks holding the evidence quote count as alternatives.
6. **The first loop (`run-003`).** Tune and held-out halves of 30 questions; five single
   changes; a recall-first keep rule picked a low-MRR baseline.
7. **An MRR-first keep rule and round 1.** MRR first; the held-out half missed MRR and NDCG@5.
8. **Round 2 planned (`run-004`).** 100 fresh questions per configuration, so each half has 50;
   judged ground truth; the pool fixed in advance.
9. **`judge_v1` labels and Chad's first spot check:** 0.80 agreement, all four errors lenient.
10. **`judge_v2` labels.** A stricter judge: every specific the answer names must be in the passage.
11. **Chad's second spot check:** 0.90 agreement, kappa 0.80, on new pairs.
12. **A second, local judge** (Qwen3.6-35B-A3B) on the same pairs: the same calls as `judge_v2`.
13. **The loop on `run-004`'s tune half.** Every change dropped; the baseline stands.
14. **The held-out half, once:** every target met.

## Self-evaluation

- **Which chunking worked best, and why?** Semantic chunks (mean MRR 0.857 across setups): they
  keep a section's explanation together where fixed-size chunks cut it, and stay short enough for
  BM25 to rank them. Fixed 512-character chunks were the weakest with vectors alone (MRR 0.712
  and 0.691).
- **Did hybrid retrieval help?** Clearly. Hybrid averages 0.878 MRR against 0.826 for BM25 and 0.782
  for vectors. BM25 alone beats vectors alone on this book. The likely reason, not measured: the book's
  questions name exact panel, button and IFC class names, which keyword search matches.
- **Did the larger embedding model help?** For vectors alone, yes (+0.058 MRR); inside the hybrid,
  barely (+0.005).
- **Did reranking help?** No. Both open-source cross-encoders lowered MRR and cost 80 to 500 times
  the search time; they are trained on web passages, not on settings tables.
- **Are the metrics trustworthy?** They are checked against hand-worked examples in the tests, and
  the ground truth was spot-checked twice by Chad and once by a second model. The judged figures
  lean slightly high; the one-chunk figures are the floor.
- **Was the result tuned on the questions it is reported on?** No. Every decision used the tune
  half; the held-out half ran once, after the loop.

## Limits found

1. **Judged labels.** The ground truth rests on an LLM judge that agrees with Chad on 0.90 of 20
   pairs and leans toward crediting a passage. The one-chunk score (held-out MRR 0.821) is the
   bound with no judge.
2. **Pooling.** Only chunks the grid ranked high were judged; a relevant chunk none of them found
   counts as not relevant.
3. **One question set per chunking configuration.** Each configuration has its own questions, so comparisons between
   chunkers include a different mix of questions (the share of Reference questions varies). The
   chapter and Reference slices are reported for that reason.
4. **Synthetic questions.** GPT-5.4 mini wrote every question from one chunk. Real users ask
   vaguer, multi-part questions; the question-answering system built next meets those.
5. **The method's usual biggest gains did not appear here.** Heading-aware chunking and the context line
   tied on MRR in round 2 and lost in round 1. The semantic chunker already keeps sections whole.
6. **Cohere Rerank is built in but was not run** (no key). Only the open-source rerankers were
   measured.
7. **Cost was not recorded.** The spend is on the OpenAI dashboard; embeddings are cached, so
   re-scoring needs no new calls.

## Data

| | |
| --- | --- |
| Source | *Bonsai BIM for Blender*, [chadjosewski/bonsai-book](https://github.com/chadjosewski/bonsai-book), tag `v1.4`, commit `910f455` (2026-12-13) |
| Chapters | 523 curated sections, 104,943 words, cut by the Bonsai help Q&A project's curation method with Chad's review carried over (`data/curation-bonsai-book-v1.4/`) |
| Reference | 277 panel-level sections, 108,648 words, cut by `mp3.reference`: screenshots, page furniture and links removed; generated "Buttons and settings" snippets inlined |
| PDF | `data/bonsai-book-v1.4.pdf`, 674 pages, built by `mp3 build-pdf`; the licence notice is on its first page |

| Chunking configuration | Chunks | Avg chars | Mid-word splits | Ends at a sentence |
| --- | ---: | ---: | ---: | ---: |
| fixed 256 / overlap 50 | 5,635 | 252 | 0 | 7 % |
| fixed 512 / overlap 100 | 2,818 | 508 | 0 | 7 % |
| sentence 5 / overlap 1 | 2,360 | 612 | 0 | 89 % |
| semantic ≤ 300 tokens | 1,339 | 866 | 0 | 83 % |
| structured (headings) ≤ 800 chars | 1,905 | 608 | 0 | 72 % |

## Quickstart

Requires Python 3.11 or later, [uv](https://docs.astral.sh/uv/) and an OpenAI API key. Copy
`config.example.toml` to `config.toml` and set the model (`gpt-5.4-mini` in the reported run). The
key is read from `OPENAI_API_KEY` only and is never written to the repository.

```
uv sync --extra rerank
uv run pytest
```

The 45 tests run offline: metrics worked by hand, the chunkers, retrieval and normalisation, the QA
rules, the judge, the loop, and one configuration end to end.

## Running the pipeline

| Step | Command | Writes (in `runs/<run-id>/`) |
| --- | --- | --- |
| 0. PDF | `uv run mp3 build-pdf` | `data/bonsai-book-v1.4.pdf` |
| Parsers | `uv run mp3 compare-parsers` | `parser_comparison.json` |
| 1. Chunk | `uv run mp3 chunk --run <run-id>` | chunk files, `chunk_stats.json`, `manifest.json` |
| 2. Questions | `uv run mp3 qa --run <run-id>` | `qa/` (one set per configuration, in two halves), with every dropped question counted |
| 3. Labels | `uv run mp3 label --run <run-id>` | `pools.json`, `labels/<judge prompt>/` |
| Spot check | `uv run mp3 spotcheck --run <run-id>`, then `--score <csv>` | a blind 20-pair sheet, then its agreement and kappa |
| 4. Grid and loop | `uv run mp3 loop --run <run-id>` | `experiments_tune.json`, `grid_tune_slices.json`, `report_card.json`, `rankings/tune/` |
| 5. Held-out | `uv run mp3 heldout --run <run-id>` | `heldout.json`, `best_config.json`, `rankings/heldout/` |
| 6. Charts | `uv run mp3 charts --run <run-id>` | `visualizations/*.png` |

Each step saves its output and reuses it, so a run can stop and resume and the scoring code can
change without new API calls. A run id is tied to its settings (PDF, parser, models, chunking,
question sampler); changing one needs a new run id. `runs/` is git-ignored; each run's reportable
files are copied to `results/<run-id>/`.

## What is in this repository

| Path | Contents |
| --- | --- |
| `src/mp3/parse.py` | pdfplumber and PyMuPDF behind one interface, their comparison, and headings from font sizes |
| `src/mp3/chunking.py` | Fixed-size, sentence, semantic and structured chunkers; every chunk keeps its offsets, page, heading path and part |
| `src/mp3/embeddings.py`, `vectorstore.py` | Batched OpenAI embeddings with retries and a disk cache; a FAISS index with add, get, search, update and delete |
| `src/mp3/retrieval.py` | BM25, vector, and hybrid by min-max normalisation or reciprocal rank fusion |
| `src/mp3/qa.py` | Question generation with Instructor, the rules checked in code, ground-truth rules |
| `src/mp3/judge.py`, `spotcheck.py` | The pooled, blind judge; the human spot-check sheet and its score |
| `src/mp3/metrics.py` | Recall@K, Precision@K, MRR, MAP, NDCG@K |
| `src/mp3/loop.py` | Grid, keep rules, the one-change loop and the held-out run |
| `src/mp3/rerank.py` | Cross-encoder rerankers and Cohere Rerank behind one interface |
| `src/mp3/charts.py` | The six charts |
| `src/mp3/buildpdf.py`, `reference.py` | The PDF build and the Reference's curation |
| `prompts/` | `qa_v1`, `judge_v1`, `judge_v2`; never edited once a run used them |
| `data/` | The PDF and the curated v1.4 sections it is built from, with their licence notices |
| `results/` | `parser_comparison.json`, and each run's results (`run-004` is the one reported) |
| `visualizations/` | The six charts for `run-004` |
| `docs/REQUIREMENTS-CHECK.md` | The project's final checklist, item by item, with evidence |
| `docs/QA-SPOTCHECK.md` | Five sample questions per configuration, for Chad's quality review |
| `ITERATION_LOG.md` | Every change, with its hypothesis, result and decision |
| `tests/` | 45 offline tests |

## Sources

- *Bonsai BIM for Blender* v1.4, by Chad Josewski. Book text under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); its code samples under GPL-3.0.
  The Reference's settings tables quote Bonsai's source code and are GPL-3.0-or-later. The PDF in
  `data/` carries the same licences.

## Licence

Copyright © 2026 Chad Josewski. All rights reserved. See [LICENSE](LICENSE). Material from the
book (`data/`, and the passages quoted in `results/` and `docs/`) keeps its own licences, listed
under Sources.
