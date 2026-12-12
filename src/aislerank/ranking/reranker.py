"""A-06: introduce a reranker only after the retrieval baseline is measured."""

from collections.abc import Sequence

from aislerank.schemas.retrieval import Candidate


def rerank(query: str, candidates: Sequence[Candidate]) -> list[Candidate]:
    """TODO: choose a ranking method and verify it against a fixed baseline."""
    raise NotImplementedError("A-06: implement ranking or reranking")
