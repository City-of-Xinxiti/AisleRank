"""A-02: first lexical baseline. Choose tokenization, scoring, and edge cases yourself."""

from collections.abc import Sequence

from aislerank.schemas.catalog import Product
from aislerank.schemas.retrieval import Candidate


class TfidfRetriever:
    def fit(self, products: Sequence[Product]) -> None:
        """TODO: build a reproducible title/text index and retain the ID mapping."""
        raise NotImplementedError("A-02: implement TF-IDF index construction")

    def search(self, query: str, top_k: int = 10) -> list[Candidate]:
        """TODO: score and retrieve candidates; do not fill no-match cases with unrelated items."""
        raise NotImplementedError("A-02: implement lexical retrieval")
