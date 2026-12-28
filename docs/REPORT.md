# Finding the right passage in the Bonsai book: method, process and results

Chad Josewski, December 28, 2026

## Summary

I am building an assistant that answers questions from *Bonsai BIM for Blender*, my open-source book on the
openBIM add-on for Blender. An assistant like that can only be as good as its search: if the right passage is
not found, the answer cannot be right. This project built the search and measured which settings work best.

- **The final search meets all four targets** on 50 questions that were kept aside and used once. A passage
  that answers the question was in the top five every time, and first for 44 of the 50.
- **The best setup is a simple one:** passages of up to 300 tokens cut where the topic shifts, the larger of two
  embedding models, and keyword and meaning-based search combined. It takes about 3 ms per search.
- **Combining the two kinds of search beat either one alone,** on average, with both models. None of five later
  refinements improved on it.
- **The score depends on how "right" is counted.** If only the exact passage a question was written from counts,
  the main score falls from 0.932 to 0.821, below its target of 0.85. Step 5 explains why the first figure is the
  fairer one, and both are reported.

| Measure (50 held-out questions) | Target | Result | Source passage only |
| --- | --- | --- | --- |
| MRR | 0.85 | **0.932** | 0.821 |
| Recall@5 | 0.90 | **1.000** | 0.960 |
| MAP | 0.80 | **0.932** | 0.821 |
| NDCG@5 | 0.85 | **0.949** | 0.852 |

**What the measures mean.** *MRR* (mean reciprocal rank) scores a question 1 if the first result is right, 1/2 if
the second is the first right one, 1/3 for the third, then averages. *Recall@5* is the share of questions with a
right passage in the top five. *MAP* and *NDCG@5* also reward right passages placed near the top. Because any one
right passage counts as finding the answer, MAP equals MRR here.

## Method

The question was: *for this book, which way of cutting it up, which embedding model and which search method put
the right passage first?* Four rules kept the answer honest:

1. **Test, don't assume.** Every combination runs on the same book, and is scored on questions with known answers.
2. **Keep half the questions back.** Every choice is made on one half (*tune*). The other half (*held-out*) is run
   once, on the final setup only, and that is the reported result.
3. **Change one thing at a time,** and keep a change only if MRR rises while Recall@5 stays at 0.90 or more.
4. **Keep the targets fixed.** They were not lowered at any point, and runs that missed them stay on record.

```mermaid
flowchart LR
    A[Book as one PDF<br>674 pages] --> B[Cut into passages<br>5 ways]
    B --> C[Embed<br>2 models]
    B --> D[Write 100 questions<br>per way of cutting]
    C --> E[Search<br>keyword, meaning, both]
    D --> F[Label every passage<br>that answers]
    E --> G[Score 25 setups<br>tune half]
    F --> G
    G --> H[Try 5 changes<br>one at a time]
    H --> I[Final setup<br>held-out half, once]
```

## Process, step by step

### Step 1. Prepare the book

The source is release v1.4 of the book: 523 curated chapter sections (104,943 words) and the Reference, cut into
277 panel-level sections (108,648 words). They were built into one 674-page PDF, so that the project deals with
the problems a real PDF brings.

Two tools for reading PDFs were compared. Both recovered 99.9% of the words, but PyMuPDF kept them in a better
order (0.924 agreement on three-word sequences, against 0.787 for pdfplumber), mostly in tables. PyMuPDF was used
throughout.

### Step 2. Cut it into passages

| Way of cutting | Passages | Average length (characters) | End at a sentence |
| --- | ---: | ---: | ---: |
| Fixed, 256 characters, 50 overlap | 5,635 | 252 | 7% |
| Fixed, 512 characters, 100 overlap | 2,818 | 508 | 7% |
| Sentences, 5 at a time, 1 overlap | 2,360 | 612 | 89% |
| Semantic, up to 300 tokens | 1,339 | 866 | 83% |
| Structured, cut at headings, up to 800 characters | 1,905 | 608 | 72% |

*Semantic* cutting starts a new passage where the vocabulary shifts. No method split a word. Each passage keeps its
page, its position and its chapter and section.

### Step 3. Build the search

- **Keyword search** (BM25) ranks passages by the words they share with the question.
- **Meaning search** (vector) compares embeddings, using OpenAI's `text-embedding-3-small` or
  `text-embedding-3-large`, stored in a FAISS index with exact search.
- **Hybrid search** scales both scores to 0–1 and adds them, weighted 70% meaning and 30% keyword.

Five ways of cutting, times keyword search plus two models each for meaning and hybrid, gives **25 setups**.

### Step 4. Write the questions

A language model (GPT-5.4 mini) read one passage at a time and wrote a question a Bonsai user might ask, a short
answer, and an exact quote as evidence. Code then rejected any question that copied six or more words in a row,
quoted evidence that was not in the passage, or named the wrong passage.

Each way of cutting has its own 100 questions, 50 per half, spread evenly from the first page to the last. I
reviewed 25 of them beside their source passages: 24 were good and 1 was unclear.

### Step 5. Decide what counts as a right answer

This was the hardest part. The book states many facts more than once: a chapter explains a panel, the Reference
describes the same panel, and an index lists its buttons. A question written from one passage is often answered by
another, and strict scoring marks that good result as a miss.

*Example:* "How do I bring a cost schedule into Bonsai from a CSV file?" was written from the Reference's operator
index. The search puts the cost schedules chapter first, with the steps. The passage the question came from is
seventh.

So a passage counts as right if it is the source, contains the exact evidence quote, or was judged to answer the
question by a language model. The judge saw the candidates in random order and was not told which was the source.
The candidates were fixed before any setup was chosen.

I checked the judge by labelling 20 question and passage pairs myself without seeing its verdicts:

| Check | Agreement with me | Kappa | What happened |
| --- | --- | --- | --- |
| First judge prompt | 80% | 0.60 | All 4 disagreements were too generous, so the prompt was made stricter |
| Stricter prompt, 20 new pairs | **90%** | **0.80** | Used for the results. Both disagreements were still on the generous side |

Kappa is agreement beyond what chance would give; 1 is perfect. A second model run locally (Qwen3.6-35B-A3B)
matched the stricter judge on all 20 yes or no calls.

### Step 6. Run, find the flaws, run again

The final result came from the fourth run. Each earlier one exposed a problem.

| Run | Best result | What it showed | What changed next |
| --- | --- | --- | --- |
| 1 | MRR 0.939, all targets met | **Not valid.** Every question came from the first 71% of the book | Spread the questions evenly |
| 2 | MRR 0.805, missed | Many "misses" were right answers found elsewhere in the book | Count passages holding the same quote; add tune and held-out halves |
| 3 | Held-out MRR 0.807 and NDCG@5 0.823, both missed | Rewordings still counted as misses, and 30 questions per half was too few to separate setups | Add the judge; write 100 fresh questions per way of cutting |
| 4 | **Held-out MRR 0.932, all targets met** | Reported result | |

Run 1 had the highest score of all and was thrown out, because it left out the part of the book where near-identical entries are most common.

### Step 7. Compare the 25 setups

Average MRR on the tune half of run 4:

| Search | Smaller model | Larger model | No model |
| --- | ---: | ---: | ---: |
| Keyword | | | 0.826 |
| Meaning | 0.753 | 0.811 | |
| **Hybrid** | **0.875** | **0.880** | |

![MRR of all 25 setups](../results/run-004/visualizations/01_mrr_by_experiment.png)

Hybrid setups take the top four places, and 13 of the 25 setups met every target. The best was semantic passages
with the larger model and hybrid search, at MRR 0.898.

### Step 8. Try to improve on the best

| Change (tune half) | MRR | Recall@5 | Time per search | Kept? |
| --- | ---: | ---: | ---: | --- |
| **Best setup from step 7** | **0.898** | **0.980** | **2.7 ms** | **Yes** |
| Cut at headings instead | 0.898 | 0.960 | 3.1 ms | No |
| Add the chapter and section to each passage | 0.898 | 0.980 | 3.1 ms | No, no gain |
| Combine by rank instead of score | 0.891 | 0.980 | 3.2 ms | No |
| Re-order results with a small reranker (ms-marco) | 0.839 | 0.980 | 215 ms | No |
| Re-order results with a larger reranker (bge) | 0.880 | 0.960 | 1,322 ms | No |

Nothing beat the simple setup. The two rerankers, models that re-read the top 20 results, lowered the score and
were 80 and nearly 500 times slower.

### Step 9. Run the held-out half, once

The final setup was run on the 50 questions kept aside. The code refuses a second run unless it is forced, and
records it if so. No second run was made.

## Results

**Where the first right passage appeared, 50 held-out questions:**

| Position | 1st | 2nd | 3rd | 4th | 5th | Lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Questions | 44 | 4 | 1 | 1 | 0 | 0 |

**By part of the book:** MRR 0.917 on 29 chapter questions and 0.952 on 21 Reference questions. The Reference was
the weak point in run 3, at 0.61.

**How sure is this?** Fifty questions is a modest sample. Redrawing them at random 20,000 times gives a 95% range of
**0.88 to 0.98** for the MRR of 0.932, so the 0.85 target is cleared even at the low end. With the source passage only,
the range is 0.74 to 0.90, which includes the target: on that stricter count, the target is neither clearly met nor
clearly missed.

## What I learned

1. **Search both ways.** Combining keyword and meaning search beat either alone. Once combined, the larger model
   added only 0.005 on average.
2. **Check where the questions come from.** The best score of the project came from a biased sample.
3. **Look at the misses before changing the search.** In run 2 much of the problem was in the scoring.
4. **Check the judge too.** The first prompt looked reasonable and was wrong in the flattering direction.
5. **More machinery isn't always better.** The rerankers cost time and lowered the score on this book.

## Limits

- **The scoring rule was developed during the project.** Multiple right passages, the judge and the rule for keeping
  changes were adopted after seeing earlier runs. The final questions were new, and the held-out half was untouched.
- **The judge leans generous.** It credited 2 of the 12 pairs I had not marked as answering, so the true MRR may be
  somewhat lower than 0.932. The source-only figure is the cautious one.
- **The judge checks are small:** 20 pairs each. In the first, one passage was shown to me with the matching text in
  bold, which may have steered that label. The second check, which the results rest on, had no such marking.
- **Passages outside the candidate pool were never judged** and count as wrong.
- **Each way of cutting has its own questions.** Small differences between them may come from the questions.
- **The questions are synthetic.** Each was written from a single passage. Real users ask vaguer questions, and some
  need several passages.
- **This is one book.** The settings may not carry over to other documents.
- **Not measured:** the Cohere reranker, which is built in but was not run, the cost of the model calls, and the
  quality of written answers, which is the next project.

## Reproduce it

Setup is in the [README](../README.md#quickstart). For a new run, with an OpenAI API key set:

```
uv run mp3 chunk     --run run-005
uv run mp3 qa        --run run-005
uv run mp3 label     --run run-005
uv run mp3 spotcheck --run run-005
uv run mp3 loop      --run run-005
uv run mp3 heldout   --run run-005
uv run mp3 charts    --run run-005
```

New questions are generated each time, so scores will differ a little.

## Where the evidence is

| Evidence | File |
| --- | --- |
| Final result | `results/run-004/heldout.json` |
| The 25 setups | `results/run-004/experiments_tune.json` |
| The five changes | `results/run-004/report_card.json` |
| Top 20 results for each question, used for the 95% ranges | `results/run-004/rankings/` |
| Questions, and my review of 25 | `results/run-004/qa/`, `docs/QA-SPOTCHECK.md` |
| Judge labels and both checks | `results/run-004/labels/` |
| Earlier runs | `results/run-001/`, `results/run-003/`; run 2 is described in the log only |
| Every change, with its reason and result | `ITERATION_LOG.md` |
