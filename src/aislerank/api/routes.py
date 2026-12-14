from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from pydantic import Field

from aislerank.api.identity import authenticate
from aislerank.schemas.catalog import (
    ContractModel,
    NonEmptyText,
    ProductResponse,
    RecommendationRequest,
    RecommendationResponse,
    SearchQuery,
    SearchRequest,
    SearchResponse,
)
from aislerank.services.products import ProductService

router = APIRouter(tags=["catalog"], dependencies=[Depends(authenticate)])


def get_product_service(request: Request) -> ProductService:
    return request.app.state.service


Service = Annotated[ProductService, Depends(get_product_service)]


# Register the fixed search route before /products/{product_id}.
@router.get("/products/search", response_model=SearchResponse)
def search_products(
    http: Request, response: Response, params: Annotated[SearchQuery, Query()], service: Service
) -> SearchResponse:
    request = SearchRequest(query=params.q, **params.model_dump(exclude={"q"}))
    visitor = getattr(http.state, "visitor", request.user_id)
    request = request.model_copy(update={"user_id": visitor})
    from time import perf_counter

    start = perf_counter()
    shadow = http.headers.get("X-Rank-Shadow") == "1"
    result = service.search_products(request, shadow=shadow)
    response.headers["X-Rank-Snapshot"] = result.catalog_id + "." + service.strategy
    if hasattr(http.app.state, "search_strategy"):
        http.app.state.search_strategy.labels(
            result.strategy, "shadow" if shadow else "primary"
        ).observe(perf_counter() - start)
    if hasattr(http.app.state, "search_hits"):
        http.app.state.search_hits.observe(result.total_matches)
    if visitor and not shadow and service.settings.postgres_dsn:
        return service.feedback.register(
            visitor,
            http.state.request_id,
            result,
            result.strategy,
            params.q if params.sort == "relevance" else None,
        )
    return result


@router.get("/products/suggestions")
def suggestions(service: Service, q: str = "", limit: int = Query(default=6, ge=1, le=10)):
    return {"suggestions": service.suggest(q, limit)}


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
    http: Request,
    response: Response,
    service: Service,
) -> RecommendationResponse:
    visitor = getattr(http.state, "visitor", params.user_id)
    params = params.model_copy(update={"user_id": visitor})
    response.headers["X-Rank-Variant"] = service.recommendation_mode(params.user_id)
    result = service.recommend_products(params)
    if hasattr(http.app.state, "variants"):
        http.app.state.variants.labels(response.headers["X-Rank-Variant"]).observe(
            len(result.items)
        )
    if service.settings.postgres_dsn:
        return service.feedback.register(
            visitor, http.state.request_id, result, response.headers["X-Rank-Variant"]
        )
    return result


class Event(ContractModel):
    event_id: NonEmptyText
    user_id: NonEmptyText
    product_id: NonEmptyText
    request_id: NonEmptyText
    position: int = Field(ge=1)
    kind: Literal["impression", "click", "favorite", "view", "cart", "purchase"]
    event_time: int | None = Field(default=None, ge=0, le=253402300799)
    experiment: NonEmptyText | None = None
    search_query: NonEmptyText | None = Field(default=None, max_length=512)
    source_dataset: NonEmptyText | None = None
    source_record_id: NonEmptyText | None = None
    catalog_id: NonEmptyText | None = None


@router.post("/events")
def record_event(event: Event, service: Service, http: Request):
    import time

    if service.settings.postgres_dsn:
        if event.kind == "purchase" and service.settings.event_origin != "synthetic":
            raise HTTPException(403, "请从订单页操作。")
        event = service.feedback.attribute(event, getattr(http.state, "visitor", event.user_id))
    if event.event_time is not None and hasattr(http.app.state, "event_lag"):
        http.app.state.event_lag.observe(max(0, time.time() - event.event_time))
    response = service.get_product(event.product_id, event.source_dataset, event.source_record_id)
    if event.catalog_id and event.catalog_id != response.catalog_id:
        raise HTTPException(409, "商品目录已更新，请重新搜索。")
    vector = None
    if event.search_query and event.source_dataset and event.catalog_id:
        from aislerank.retrieval.indexed import rank_features
        from aislerank.retrieval.query import parse

        try:
            query = parse(event.search_query, multilingual=True).query
        except ValueError:
            query = None
        if query:
            item = response.item
            vector = rank_features(query, item.title, item.average_rating, item.rating_number)
    return {"recorded": service.feedback.record(event, vector)}
