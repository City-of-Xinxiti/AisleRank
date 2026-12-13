"""HTTP contracts only. Business execution belongs in services and learning modules."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request

from aislerank.schemas.catalog import (
    ProductResponse,
    RecommendationRequest,
    RecommendationResponse,
    SearchQuery,
    SearchRequest,
    SearchResponse,
)
from aislerank.services.products import ProductService

router = APIRouter(tags=["catalog"])


def get_product_service(request: Request) -> ProductService:
    return request.app.state.service


Service = Annotated[ProductService, Depends(get_product_service)]


# Register the fixed search route before /products/{product_id}.
@router.get("/products/search", response_model=SearchResponse)
def search_products(params: Annotated[SearchQuery, Query()], service: Service) -> SearchResponse:
    request = SearchRequest(query=params.q, **params.model_dump(exclude={"q"}))
    return service.search_products(request)


@router.get("/products/{product_id}", response_model=ProductResponse)
def get_product(
    product_id: Annotated[str, Path(min_length=1)],
    service: Service,
    source_dataset: Annotated[str | None, Query(min_length=1)] = None,
    source_record_id: Annotated[str | None, Query(min_length=1)] = None,
) -> ProductResponse:
    return service.get_product(product_id, source_dataset, source_record_id)


@router.get("/recommendations", response_model=RecommendationResponse)
def recommend_products(
    params: Annotated[RecommendationRequest, Query()],
    service: Service,
) -> RecommendationResponse:
    return service.recommend_products(params)
