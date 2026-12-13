"""Hand-checkable metric examples; these are not a dataset quality report."""

import math

import pytest

from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k


def test_recall_counts_distinct_parents_within_display_slots():
    assert recall_at_k(["A", "A", "B"], {"A", "B"}, k=2) == 0.5
    assert recall_at_k(["A", "A", "B"], {"A", "B"}, k=3) == 1
    assert recall_at_k([], {"A"}) == 0
    assert recall_at_k(["A"], set()) == 0


def test_ndcg_has_known_ideal_and_penalizes_duplicate_cards():
    grades = {"A": 3, "B": 2}
    assert ndcg_at_k(["A", "B"], grades, 2) == 1
    assert ndcg_at_k(["B", "A"], grades, 2) == pytest.approx(
        (3 + 7 / math.log2(3)) / (7 + 3 / math.log2(3))
    )
    assert ndcg_at_k(["A", "A"], grades, 2) == pytest.approx(7 / (7 + 3 / math.log2(3)))
    assert ndcg_at_k(["A"], {}) == 0
    assert ndcg_at_k(["A"], {"A": 0}) == 0


def test_metric_parameters_are_validated():
    with pytest.raises(ValueError):
        recall_at_k([], set(), 0)
    with pytest.raises(ValueError):
        ndcg_at_k([], {"A": -1})
