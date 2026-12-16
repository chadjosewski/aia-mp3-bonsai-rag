"""Metric functions checked against hand calculations."""

import math

import pytest

from mp3.metrics import (average_precision, evaluate, ndcg_at_k, precision_at_k, recall_at_k,
                         reciprocal_rank)

RANKED = ["a", "b", "c", "d", "e"]


def test_recall_and_precision_single_relevant():
    rel = {"c"}
    assert recall_at_k(RANKED, rel, 1) == 0
    assert recall_at_k(RANKED, rel, 3) == 1
    assert precision_at_k(RANKED, rel, 5) == pytest.approx(0.2)  # the brief's 1/K ceiling


def test_recall_multiple_relevant():
    assert recall_at_k(RANKED, {"b", "z"}, 5) == 0.5


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, {"a"}) == 1.0
    assert reciprocal_rank(RANKED, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"z"}) == 0.0


def test_average_precision_by_hand():
    # relevant b (rank 2) and d (rank 4): (1/2 + 2/4) / 2 = 0.5
    assert average_precision(RANKED, {"b", "d"}) == pytest.approx(0.5)
    # a relevant item never retrieved counts as 0: (1/1) / 2
    assert average_precision(RANKED, {"a", "z"}) == pytest.approx(0.5)


def test_ndcg_by_hand():
    # one relevant at rank 2: (1/log2(3)) / 1
    assert ndcg_at_k(RANKED, {"b"}, 5) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"a"}, 5) == 1.0
    assert ndcg_at_k(RANKED, {"e"}, 3) == 0.0
    # two relevant at ranks 1 and 3; ideal ranks 1 and 2
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"a", "c"}, 5) == pytest.approx(expected)


def test_single_relevant_map_equals_mrr():
    runs = [(RANKED, {"a"}), (RANKED, {"c"}), (RANKED, {"z"})]
    m = evaluate(runs, [1, 5])
    assert m["mrr"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert m["map_score"] == pytest.approx(m["mrr"])
    assert m["recall_at_k"]["5"] == pytest.approx(2 / 3)
    assert m["total_queries"] == 3


def test_evaluate_rejects_empty():
    with pytest.raises(ValueError):
        evaluate([], [5])
