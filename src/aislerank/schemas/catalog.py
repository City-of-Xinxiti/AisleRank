"""Catalog contract v0.1. Keep both services aligned; check-service-contracts.py verifies it."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, model_validator

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Currency = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
TopK = Annotated[int, Field(ge=1, le=50)]
Price = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProductSource(ContractModel):
    dataset: NonEmptyText
    record_id: NonEmptyText
    url: HttpUrl | None = None


class Product(ContractModel):
    product_id: NonEmptyText
    title: NonEmptyText
    price: Price | None = None
    currency: Currency | None = None
    image_url: HttpUrl | None = None
    score: float | None = Field(default=None, description="Ranking score, not a probability.")
    source: ProductSource


class SearchRequest(ContractModel):
    query: NonEmptyText
    top_k: TopK = 10
    max_price: Price | None = None
    currency: Currency | None = None

    @model_validator(mode="after")
    def budget_requires_currency(self) -> Self:
        if self.max_price is not None and self.currency is None:
            raise ValueError("currency is required when max_price is provided")
        return self


class SearchQuery(ContractModel):
    """HTTP query uses q; Python tools use SearchRequest.query."""

    q: NonEmptyText
    top_k: TopK = 10
    max_price: Price | None = None
    currency: Currency | None = None

    @model_validator(mode="after")
    def budget_requires_currency(self) -> Self:
        if self.max_price is not None and self.currency is None:
            raise ValueError("currency is required when max_price is provided")
        return self


class SearchResponse(ContractModel):
    catalog_id: NonEmptyText
    query: NonEmptyText
    items: list[Product]
    warnings: list[str] = Field(default_factory=list)


class ProductResponse(ContractModel):
    catalog_id: NonEmptyText
    item: Product
    warnings: list[str] = Field(default_factory=list)


class RecommendationRequest(ContractModel):
    user_id: NonEmptyText
    top_k: TopK = 10


class RecommendationResponse(ContractModel):
    catalog_id: NonEmptyText
    user_id: NonEmptyText
    items: list[Product]
    warnings: list[str] = Field(default_factory=list)
