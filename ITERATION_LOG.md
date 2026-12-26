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

### Iteration 4: even coverage of the book (run-002)
- **Date**: 2026-12-16
- **Change**: QA sampler `per_stratum_v2`: the book is cut into 30 equal strata of chunks and one
  question is kept per stratum (up to four candidates tried). Everything else as run-001.
- **Hypothesis**: The run-001 figures over-represent the chapters; with the Reference tested in
  proportion, scores drop.
- **Result**: Scores dropped. Best `embed-3-large_fixed_512_100_hybrid`: MRR 0.805 (target 0.85,
  missed), Recall@5 0.933, MAP 0.805, NDCG@5 0.829 (target 0.85, missed). QA drops were few
  (3 to 5 per set; no stratum went without a question). Reranking lowered MRR to 0.660.
  Tracing the misses of the two best fixed-size configurations to the first wrong step: 6 of 14
  Reference questions miss against 2 of 16 chapter questions, and the top result usually holds the
  answer in another place: the chapter and the Reference describe the same panel, and the operator
  index repeats each button's tooltip ("Assign Group", "Toggle Grids", Deflection Tolerance). Under
  one relevant chunk per question those correct hits are misses.
- **Decision**: Keep the sampler. Score with the brief's suggested multi-chunk relevance (D-PLAN.108).
- **Next step**: Re-score run-002 (no new API calls).

### Iteration 5: evidence-match ground truth (run-002 re-scored)
- **Date**: 2026-12-16
- **Change**: `qa.relevance = "evidence_match"`: a question's relevant chunks are its source chunk
  plus every chunk of the same configuration containing its exact evidence quote. Same questions,
  same rankings. Chosen after seeing run-002 (stated, not hidden); the targets are unchanged and the
  one-chunk figures are reported beside it.
- **Hypothesis**: Most run-002 misses are correct chunks other than the source.
- **Result**: 4 to 7 questions per configuration gain a second relevant chunk (fixed 256: 7,
  fixed 512: 4, sentence: 7, semantic: 5). Where the extra chunks are: fixed 256, 12 of 15 elsewhere
  in the book and 3 the overlap neighbour; sentence 5/1, 5 of 7 the overlap neighbour. Offline
  re-score from the cached embeddings: best `embed-3-small_sent_5_1_hybrid` MRR 0.896, Recall@5
  1.000, MAP 0.863, NDCG@5 0.906 (one-chunk MRR 0.797). The final figures are the run's own
  output in `results/run-002/`.
- **Decision**: To be set by the re-run's figures.

**Correction to iteration 5 (2026-12-16):** the evidence-match chunks are alternatives (any one of
them answers the question), as in the course's search guide, but the first implementation scored
them as all required, which lowered Recall@5, MAP and NDCG@5. Scored as alternatives, MRR is
unchanged and the offline re-score of the best configuration is MRR 0.896, Recall@5 1.000,
MAP 0.896, NDCG@5 0.922.

### Iteration 6: the course search guide's loop (run-003, planned)
- **Date**: 2026-12-16
- **Change**: Following *Build and measure a search system (RAG)* (Unit 13 guide), D-PLAN.109:
  60 questions per chunking configuration, one per stratum, alternating into a tune half and a
  held-out half (30 each); the grid and every decision use the tune half only; one change at a
  time from the best grid setup of the brief's chunkers, kept if Recall@5 rises or stays equal
  while MRR rises: (1) structure-aware chunking at the PDF's headings (`structured`, max 800
  chars), (2) a context line ("From: chapter > section") embedded and indexed with each chunk,
  (3) hybrid with reciprocal rank fusion, (4) the ms-marco cross-encoder, (5) `BAAI/bge-reranker-base`;
  the final setup runs on the held-out half once, and that row is reported. Every setup's
  per-question top 20 is saved; scores are also given per slice (chapters / Reference) and with
  one relevant chunk.
- **Hypothesis**: Headings and the context line separate the chapter, Reference-panel and
  operator-index copies of the same text, which is where run-002 lost its rank-1 hits.
- **Result** (tune half, 30 questions per configuration; evidence-match ground truth). QA drops
  per set: 3 to 13 (copied phrase, evidence not in chunk). The structure-aware chunker gives 1,905
  chunks (avg 608 chars). Best grid rows by MRR: `embed-3-small_sentence_5_1_hybrid` MRR 0.908,
  Recall@5 0.933; `embed-3-large_fixed_256_50_hybrid` 0.903 / 0.967. With the guide's keep rule
  (Recall@5 first) the baseline was `embed-3-small_semantic_300_vector` (Recall@5 1.000, MRR 0.829);
  then structure-aware chunking 0.797 (dropped), context line 0.739 (dropped), RRF 0.828 (dropped),
  ms-marco reranker 0.817 (dropped), bge-reranker-base 0.833 (kept, +0.004, about a tenth of a
  question). Final on the tune half: MRR 0.833, below the 0.85 target. Card kept as
  `report_card_guide_recall.json`.
- **Decision**: The guide's rule suits a goal of finding every passage, with ranking left to a
  reranker; it chose the baseline on a one-question Recall@5 margin (1.000 against 0.933) over
  setups with MRR 0.90. The brief's primary metric is MRR. Re-run the loop with the brief's rule
  (D-PLAN.110): highest MRR among setups with Recall@5 >= 0.90. Still tune half only; the held-out
  half has not been run.

### Iteration 7: run-003 with the brief's keep rule, and the held-out half (round 1 result)
- **Date**: 2026-12-16
- **Change**: Loop re-run with the brief's keep rule (D-PLAN.110), then the held-out half once.
- **Result, tune half (report card)**: baseline `embed-3-small_sentence_5_1_hybrid` MRR 0.908,
  Recall@5 0.933; structure-aware chunking 0.839 (dropped); context line 0.851 (dropped); RRF 0.851
  (dropped); ms-marco reranker 0.866 (dropped); bge-reranker-base 0.916, Recall@5 0.967 (kept; the
  MRR gain is about a fifth of a question, and each search goes from 3.5 ms to 1.3 s on CPU).
- **Result, held-out half (the reported row, round 1)**: `embed-3-small_sentence_5_1_hybrid` +
  `bge-reranker-base`: Recall@5 0.900 (met), MRR 0.807 (missed), MAP 0.807 (met), NDCG@5 0.823
  (missed); MRR with one relevant chunk 0.782. Chapters slice (20 questions): Recall@5 1.00, MRR
  0.91. Reference slice (10): Recall@5 0.70, MRR 0.61.
- **All 60 questions (after the held-out run, for the report card only)**: the final setup Recall@5
  0.933, MRR 0.862; the dropped structure-aware setup (`embed-3-large_structured_800_hybrid`)
  Recall@5 0.983, MRR 0.911, NDCG@5 0.929, which its tune half (MRR 0.839) did not show. With 30
  questions a half and a different question set per chunker, a setup's score moves by several
  questions between halves; the round-1 choices rest on that noise.
- **Diagnosis (tune half only, the guide's step 12)**: of the final setup's 4 tune misses, the top
  result answers the question in at least one (the IFC header pencil: chapter 5 says it in other
  words than the Reference), and partly in two more; one is a real miss (rank 7). The exact-quote
  rule catches verbatim repeats but not the chapter-versus-Reference paraphrases, which dominate the
  Reference slice.
- **Decision**: MP3 does not meet the targets in round 1; this row stands as round 1's result and
  the held-out half is not tuned on. Next round to be decided (D-PLAN.111).

### Iteration 8: round 2 (run-004), planned
- **Date**: 2026-12-16
- **Change** (D-PLAN.111): fresh questions (seed 29), 100 per chunking configuration, alternating
  into a tune half and a held-out half of 50; ground truth `judged`: the source chunk, every chunk
  holding the exact evidence quote, and every pooled chunk an LLM judge (`gpt-5.4-mini`,
  `judge_v1`) finds answers the question on its own. The pool is fixed before any decision: per
  question, the chunks the five grid setups of its configuration rank above the source (or in their
  top 10). The judge is blind to which candidate is the source (shuffled in as a control). Chad
  spot-checks 20 tune-half verdicts blind before the loop. The loop, keep rule (D-PLAN.110) and
  held-out-once rule are unchanged.
- **Hypothesis**: Half the round-1 Reference misses were paraphrases of the answer elsewhere in the
  book; judged labels score them as hits, and 50-question halves halve the noise of round 1.
- **Pool size estimate** (from run-003's questions): 2.4 to 5.3 candidates per question.

### Iteration 9: run-004 questions, judge_v1 labels and Chad's first spot check
- **Date**: 2026-12-16
- **Result**: 100 questions per configuration (drops 14 to 26 per set: copied phrase, evidence not in
  chunk, one id mismatch). Judge `judge_v1` over the fixed pool: 309 to 469 candidates per
  configuration; the source (shuffled in, unmarked) judged "yes" for 95 to 100 of 100 questions; a
  second "yes" chunk for 27 to 45 questions per configuration. Chad's blind check of 20 tune-half
  pairs: agreement 0.80, kappa 0.60; the judge said yes on all 6 of Chad's yes, and not-yes on 10 of
  14 of his not-yes. All four disagreements are the judge saying yes where Chad said no or partly;
  two credit a passage that describes a button but lacks the `bim.*` identifier the answer names.
- **Decision**: The judge is lenient in the direction that inflates the scores. A stricter prompt,
  `judge_v2` (every specific the answer names must be in the passage; doubt goes to partly), labels
  the same pool; a fresh blind spot check of 20 new pairs decides whether its labels are used
  (D-PLAN.111 addendum). `judge_v1` labels and spot check are kept under `labels/judge_v1/`.

### Iteration 10: judge_v2 labels (run-004)
- **Date**: 2026-12-16
- **Result**: `judge_v2` over the same pool. Questions with a second "yes" chunk per configuration
  (v1 in brackets): fixed 256/50 23 (27), fixed 512/100 39 (45), sentence 30 (33), semantic 33 (37),
  structured 27 (30). The source control judged "yes" for 86, 91, 94, 98 and 99 of 100: lower for the
  smaller chunks, where a 256- or 512-character chunk often cuts off a specific the answer names
  (v2 then says partly). The source chunk stays relevant in every scoring rule.
- **Next step**: Chad's second blind spot check (20 new pairs); the loop runs on `judge_v2` labels
  only if it holds. The v2 answer key is committed after the check, so the repository cannot unblind it.

### Iteration 11: Chad's blind spot check of judge_v2
- **Date**: 2026-12-16
- **Result**: 20 new tune-half pairs (none from the first sheet): agreement 0.90, kappa 0.80
  (judge_v1: 0.80, 0.60). The judge said yes on all 8 of Chad's yes, and not-yes on 10 of his 12
  not-yes. Both disagreements are still the judge saying yes where Chad said partly (row 1, an
  identifier whose row is cut off at the top) or no (row 7, a passage on material sets for a
  question about property sets), so the remaining error still leans toward crediting a passage.
- **Decision**: The `judge_v2` labels are used for run-004 (D-PLAN.112: the check held). Every
  result also reports the one-chunk score, which no judge touches, and the README states the
  judge's measured lean (2 of 12 not-yes pairs credited).
- **Next step**: the loop on the tune half, then the held-out half once.

### Iteration 12: a second, local judge on spot check 2
- **Date**: 2026-12-16
- **Change**: Chad ran Qwen3.6-35B-A3B locally over the same 20 blind pairs.
- **Result**: Qwen against Chad: agreement 0.90, kappa 0.80, differing on rows 1 and 7, the same two
  rows as GPT-5.4 mini (`judge_v2`). Qwen against `judge_v2`: identical on every yes/not-yes call
  (1.00), and the same three-way verdict on 19 of 20. (`labels/judge_v2/spotcheck_second_judge.md`)
- **Decision**: The two disagreements are shared by two independent judges, which marks them as
  borderline rows rather than a quirk of one model or prompt. A small local model judges as well as
  the hosted one on this sample: evidence for running the judge locally in later work. Open: the
  Qwen run's prompt and serving setup, for the record.

### Iteration 13: run-004 loop on the tune half (judge_v2 labels, brief's keep rule)
- **Date**: 2026-12-16
- **Result** (50 tune questions per configuration): 13 of the 25 grid setups meet all four targets.
  Baseline (best of the brief's chunkers) `embed-3-large_semantic_300_hybrid` (alpha 0.7): Recall@5
  0.980, MRR 0.898, MAP 0.898, NDCG@5 0.919, 2.7 ms per search; chapters slice (29) MRR 0.89,
  Reference slice (21) MRR 0.90. Every change dropped: structure-aware chunking MRR 0.898 (equal,
  Recall@5 0.960), context line 0.898 (equal MRR and Recall@5, so not kept), RRF 0.891, ms-marco
  reranker 0.839 (215 ms), bge-reranker-base 0.880 (1.3 s).
- **Decision**: Final setup `embed-3-large_semantic_300_hybrid_a0.7`, with no reranker. Next: the
  held-out half, once.

### Iteration 14: run-004 held-out half (round 2 result)
- **Date**: 2026-12-16
- **Result** (run once, 50 held-out questions): `embed-3-large_semantic_300_hybrid_a0.7`: Recall@5
  1.000, MRR 0.932, MAP 0.932, NDCG@5 0.949. Every target is met. Chapters slice (29) MRR 0.917,
  Reference slice (21) MRR 0.952, both Recall@5 1.00. With one relevant chunk (no judge) MRR 0.821.
- **Decision**: This held-out row is MP3's reported result. The held-out half is not run again.

### Iteration 15: Chad's question-quality review (run-004)
- **Date**: 2026-12-26
- **Change**: None to the pipeline. Chad reviewed the 25 questions of `docs/QA-SPOTCHECK.md`
  (5 per chunking configuration, tune half, seed 5), one at a time, each shown with its reference
  answer and the source passage exactly as chunked, and marked each ok / too easy / unclear /
  wrong source.
- **Result**: 24 ok, 1 unclear (question 13, semantic configuration: the Update Representation
  operator and its tessellation side effect); none too easy, none from the wrong source
  (`results/run-004/qa_review_chad.json`).
- **Decision**: The brief's quality check of the synthetic questions is met. The reported result
  is unchanged; the one unclear question stays in the set, as the held-out result is not re-run.
- **Next step**: Demo video and code licence.
