"""Information-retrieval metrics: Recall@K, Precision@K, MRR, MAP and NDCG@K (binary relevance).

Each function takes one query's ranked list of chunk ids and its set of relevant ids; `evaluate`
averages them over a query set. Definitions follow the course brief.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(relevant & set(ranked[:k])) / k


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, cid in enumerate(ranked, start=1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def average_precision(ranked: Sequence[str], relevant: set[str]) -> float:
    """Mean of precision at each rank where a relevant item appears, over all relevant items.

    Relevant items never retrieved contribute 0 (the standard definition), so the depth of the
    ranked list matters; the grid scores a ranking of depth max(k_values).
    """
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, cid in enumerate(ranked, start=1):
        if cid in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, cid in enumerate(ranked[:k], start=1) if cid in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def as_alternatives(ranked: Sequence[str], relevant: set[str]) -> tuple[list[str], set[str]]:
    """Score relevant chunks as alternatives: any one of them answers the question.

    The first relevant chunk in the ranking becomes the single gold item and later ones are dropped,
    so Recall@K is 1 when any alternative is in the top K, and MRR, MAP and NDCG use that first hit.
    (The course's search guide: a fact on two pages is listed as alternatives, "either one counts".)
    """
    out, hit = [], False
    for cid in ranked:
        if cid in relevant:
            if not hit:
                out.append("__gold__")
                hit = True
        else:
            out.append(cid)
    return out, {"__gold__"}


def evaluate(runs: Iterable[tuple[Sequence[str], set[str]]], k_values: Sequence[int],
             alternatives: bool = False) -> dict:
    runs = list(runs)
    if alternatives:
        runs = [as_alternatives(r, rel) for r, rel in runs]
    n = len(runs)
    if n == 0:
        raise ValueError("no queries to evaluate")

    def mean(xs):
        return sum(xs) / n

    return {
        "recall_at_k": {str(k): mean(recall_at_k(r, rel, k) for r, rel in runs) for k in k_values},
        "precision_at_k": {str(k): mean(precision_at_k(r, rel, k) for r, rel in runs) for k in k_values},
        "mrr": mean(reciprocal_rank(r, rel) for r, rel in runs),
        "map_score": mean(average_precision(r, rel) for r, rel in runs),
        "ndcg_at_k": {str(k): mean(ndcg_at_k(r, rel, k) for r, rel in runs) for k in k_values},
        "total_queries": n,
    }
