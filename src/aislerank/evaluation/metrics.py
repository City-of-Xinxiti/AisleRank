"""A-04: implement and test evaluation formulas yourself. No placeholder scores."""

from collections.abc import Mapping, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int = 10) -> float:
    """TODO: define empty-label and duplicate handling, then calculate Recall@K."""
    raise NotImplementedError("A-04: implement Recall@K")


def ndcg_at_k(retrieved: Sequence[str], relevance: Mapping[str, int], k: int = 10) -> float:
    """TODO: define gains and discounting, then calculate NDCG@K."""
    raise NotImplementedError("A-04: implement NDCG@K")
