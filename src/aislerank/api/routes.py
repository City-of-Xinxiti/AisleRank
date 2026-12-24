from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
)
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
from aislerank.services.releases import assignments

router = APIRouter(tags=["catalog"], dependencies=[Depends(authenticate)])


def get_product_service(request: Request) -> ProductService:
    from aislerank.data.incremental import current

    return current(request.app)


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
    if (
        service.settings.account_secret
        and not shadow
        and visitor
        and not getattr(http.state, "service", None)
    ):
        from aislerank.commerce.ads import mix
        from aislerank.commerce.metrics import record

        diagnostics = {}
        result = mix(
            service.feedback,
            result,
            request,
            visitor,
            http.state.request_id,
            service.settings.ad_mode,
            diagnostics,
            service.settings.ad_pricing,
            service.settings.reserve_ecpm,
            service.settings.ad_holdout,
        )
        record(
            service,
            http.state.request_id,
            "search",
            result.strategy,
            visitor,
            result.items,
            perf_counter() - start,
            service.settings.ad_mode != "off"
            and request.sort == "relevance"
            and not request.group_id
            and len(result.items) >= 3,
            fallback=diagnostics.get("fallback", False),
        )
    response.headers["X-Rank-Snapshot"] = result.catalog_id + "." + service.strategy
    if hasattr(http.app.state, "search_strategy"):
        http.app.state.search_strategy.labels(
            result.strategy, "shadow" if shadow else "primary"
        ).observe(perf_counter() - start)
    if hasattr(http.app.state, "search_hits"):
        http.app.state.search_hits.observe(result.total_matches)
    if visitor and not shadow and service.settings.postgres_dsn:
        exps = service.settings.experiments
        allocation = assignments(
            visitor,
            exps,
            int(http.headers["x-aisle-time"])
            if hasattr(http.state, "visitor") and "x-aisle-time" in http.headers
            else None,
        )
        surface = None if getattr(http.state, "service", None) else "search"
        route = getattr(http.state, "allocation", None)
        if route:
            eid, variant, served = route
            for exp in exps:
                if exp.layer == "search":
                    allocation.pop(exp.id, None)
            if eid:
                allocation[eid] = variant
        else:
            served = "base"
        return service.feedback.register(
            visitor,
            http.state.request_id,
            result,
            result.strategy,
            params.q if params.sort == "relevance" else None,
            assignments=allocation,
            surface=surface,
            served=served + "/" + result.strategy,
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
    background: BackgroundTasks,
    http: Request,
    response: Response,
    service: Service,
) -> RecommendationResponse:
    visitor = getattr(http.state, "visitor", params.user_id)
    params = params.model_copy(update={"user_id": visitor})
    allocation = assignments(
        visitor,
        service.settings.experiments,
        int(http.headers["x-aisle-time"])
        if hasattr(http.state, "visitor") and "x-aisle-time" in http.headers
        else None,
    )
    mode = service.recommendation_mode(visitor, allocation)
    shadow = service.policy.enabled and service.settings.recommendation_shadow
    variant = mode if shadow else mode + service.policy.suffix
    response.headers["X-Rank-Variant"] = variant
    from time import perf_counter

    start = perf_counter()
    result = service.recommend_products(params, mode=mode)
    if shadow:

        def compare():
            import logging

            begin = perf_counter()
            try:
                other = service.recommend_products(params, mode=mode, candidate=True)
                overlap = len(
                    {p.product_id for p in result.items} & {p.product_id for p in other.items}
                )
                logging.getLogger("aislerank").info(
                    "recommend_shadow version=%s overlap=%d count=%d duration_ms=%.2f",
                    mode + service.policy.suffix,
                    overlap,
                    len(other.items),
                    (perf_counter() - begin) * 1000,
                )
            except Exception:
                logging.getLogger("aislerank").warning("Recommendation comparison failed")

        background.add_task(compare)
    if service.settings.account_secret and not getattr(http.state, "service", None):
        from aislerank.commerce.metrics import record

        record(
            service,
            http.state.request_id,
            "recommendation",
            variant,
            visitor,
            result.items,
            perf_counter() - start,
            False,
        )
    if hasattr(http.app.state, "variants"):
        http.app.state.variants.labels(response.headers["X-Rank-Variant"]).observe(
            len(result.items)
        )
    if service.settings.postgres_dsn:
        return service.feedback.register(
            visitor,
            http.state.request_id,
            result,
            variant,
            assignments=allocation,
            surface=None if getattr(http.state, "service", None) else "recommendation",
        )
    return result


class Display(ContractModel):
    session_id: NonEmptyText
    catalog: NonEmptyText
    cards: list[tuple[NonEmptyText, NonEmptyText, NonEmptyText]] = Field(
        min_length=1, max_length=50
    )


@router.post("/pilot/lists")
def displayed(payload: Display, http: Request, service: Service):
    if getattr(http.state, "service", None) != "pilot":
        raise HTTPException(403, "请重新访问。")
    items = []
    for item, dataset, record in payload.cards:
        detail = service.get_product(item, dataset, record)
        if detail.catalog_id != payload.catalog:
            raise HTTPException(409, "请刷新商品列表。")
        items.append(detail.item)
    if service.settings.postgres_dsn:
        result = RecommendationResponse(
            user_id=http.state.visitor, catalog_id=payload.catalog, items=items
        )
        service.feedback.register(
            http.state.visitor,
            http.state.request_id,
            result,
            "pilot",
            session=payload.session_id,
            trace=http.headers["x-gateway-request-id"],
            assignments=assignments(http.state.visitor, service.settings.experiments),
        )
    return {"request_id": http.state.request_id}


class Event(ContractModel):
    session_id: NonEmptyText | None = None
    trace_id: NonEmptyText | None = None
    assignments: dict[str, str] | None = None
    event_id: NonEmptyText
    user_id: NonEmptyText
    product_id: NonEmptyText
    request_id: NonEmptyText
    position: int = Field(ge=1)
    kind: Literal["impression", "click", "favorite", "view", "cart", "purchase"]
    dwell_ms: int | None = Field(default=None, ge=1, le=1800000)
    event_time: int | None = Field(default=None, ge=0, le=253402300799)
    experiment: NonEmptyText | None = None
    search_query: NonEmptyText | None = Field(default=None, max_length=512)
    source_dataset: NonEmptyText | None = None
    source_record_id: NonEmptyText | None = None
    catalog_id: NonEmptyText | None = None


@router.post("/events")
def record_event(event: Event, service: Service, http: Request):
    import time

    if event.dwell_ms is not None and event.kind != "view":
        raise HTTPException(422, "请检查浏览记录。")
    event = event.model_copy(update={"user_id": getattr(http.state, "visitor", event.user_id)})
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
