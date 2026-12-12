"""Service boundaries. Implement algorithms in their modules, then wire them here."""

from aislerank.config import Settings
from aislerank.schemas.catalog import (
    ProductResponse,
    RecommendationRequest,
    RecommendationResponse,
    SearchRequest,
    SearchResponse,
)


class ProductService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def search_products(self, request: SearchRequest) -> SearchResponse:
        """TODO A-01/02: load a catalog, retrieve, enforce constraints, and return evidence."""
        raise NotImplementedError("A-01/02: implement catalog loading and product search")

    def get_product(self, product_id: str) -> ProductResponse:
        """TODO A-03: look up an existing ID; distinguish missing products from failures."""
        raise NotImplementedError("A-03: implement product detail lookup")

    def recommend_products(self, request: RecommendationRequest) -> RecommendationResponse:
        """TODO A-05: implement recommendations and an explicit cold-start strategy."""
        raise NotImplementedError("A-05: implement recommendations and cold start")
