"""Catalog contract v0.6. Keep both services aligned; check-service-contracts.py verifies it."""

from typing import Annotated, Literal, Self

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


class ProductImage(ContractModel):
    """One image/view with its available resolutions; URLs may be missing."""

    variant: NonEmptyText | None = None
    thumb: HttpUrl | None = None
    large: HttpUrl | None = None
    hi_res: HttpUrl | None = None


class Product(ContractModel):
    ad_id: NonEmptyText | None = None
    campaign_id: NonEmptyText | None = None
    product_id: NonEmptyText
    title: NonEmptyText
    description: list[NonEmptyText] = Field(default_factory=list)
    features: list[NonEmptyText] = Field(default_factory=list)
    average_rating: float | None = Field(default=None, ge=1, le=5)
    rating_number: int | None = Field(default=None, ge=0)
    price: Price | None = None
    currency: Currency | None = None
    currency_assumed: bool = False
    images: list[ProductImage] = Field(default_factory=list)
    score: float | None = Field(default=None, description="Text relevance score.")
    source: ProductSource


class SearchOptions(ContractModel):
    page_strategy: NonEmptyText | None = None
    user_id: NonEmptyText | None = None
    top_k: TopK = 10
    page: int = Field(default=1, ge=1, le=10000)
    per_group_limit: int = Field(default=2, ge=1, le=10)
    group_id: NonEmptyText | None = None
    sort: Literal["relevance", "price_asc", "rating_desc"] = "relevance"
    max_price: Price | None = None
    currency: Currency | None = None
    min_rating: float | None = Field(default=None, ge=1, le=5)

    @model_validator(mode="after")
    def budget_requires_currency(self) -> Self:
        if (self.max_price is not None or self.sort == "price_asc") and self.currency is None:
            raise ValueError("currency is required for max_price or price_asc")
        return self


class SearchRequest(SearchOptions):
    query: NonEmptyText


class SearchQuery(SearchOptions):
    """HTTP query uses q; Python tools use SearchRequest.query."""

    q: NonEmptyText


class SearchGroup(ContractModel):
    product_id: NonEmptyText
    total_matches: int = Field(ge=0)


class SearchResponse(ContractModel):
    price_currencies: list[Currency] | None = None
    request_id: NonEmptyText | None = None
    page_strategy: NonEmptyText | None = None
    strategy: NonEmptyText | None = None
    suggestions: list[str] = Field(default_factory=list)
    catalog_id: NonEmptyText
    query: NonEmptyText
    items: list[Product]
    groups: list[SearchGroup] = Field(default_factory=list)
    total_matches: int = Field(default=0, ge=0)
    total_groups: int = Field(default=0, ge=0)
    visible_total: int = Field(default=0, ge=0)
    page: int = Field(default=1, ge=1)
    has_more: bool = False
    warnings: list[str] = Field(default_factory=list)


class ProductResponse(ContractModel):
    catalog_id: NonEmptyText
    item: Product
    warnings: list[str] = Field(default_factory=list)


class RecommendationRequest(ContractModel):
    user_id: NonEmptyText
    top_k: TopK = 10


class RecommendationResponse(ContractModel):
    price_currencies: list[Currency] | None = None
    request_id: NonEmptyText | None = None
    catalog_id: NonEmptyText
    user_id: NonEmptyText
    items: list[Product]
    warnings: list[str] = Field(default_factory=list)
