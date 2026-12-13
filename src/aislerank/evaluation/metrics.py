"""Parent-product retrieval metrics. Duplicate cards consume slots but earn no extra credit."""

import math
from collections.abc import Mapping, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int = 10) -> float:
    """Fraction of labelled relevant parents found in the first K displayed records.

    Empty relevance labels return 0 by convention and should be reported separately.
    """
    _check_k(k)
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(retrieved: Sequence[str], relevance: Mapping[str, int], k: int = 10) -> float:
    """Use gains 2**grade-1 and log2(rank+1); zero ideal gain returns 0."""
    _check_k(k)
    if any(not isinstance(grade, int) or grade < 0 for grade in relevance.values()):
        raise ValueError("Relevance grades must be nonnegative integers")
    seen = set()
    gains = []
    for product_id in retrieved[:k]:
        grade = 0 if product_id in seen else relevance.get(product_id, 0)
        gains.append(2**grade - 1)
        seen.add(product_id)
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
