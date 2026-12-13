"""Retrieval extension point. No index or model is created by this interface."""

from collections.abc import Sequence
from typing import Protocol

from aislerank.schemas.catalog import Product
from aislerank.schemas.retrieval import Candidate


class Retriever(Protocol):
    def fit(self, products: Sequence[Product]) -> None: ...

    def search(self, query: str, top_k: int | None = 10) -> list[Candidate]: ...
