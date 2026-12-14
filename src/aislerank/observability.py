"""Optional low-cardinality metrics and OTLP server spans."""

from fastapi import Request, Response


def instrument(app, endpoint):
    from time import perf_counter

    from opentelemetry.propagate import extract
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import SpanKind
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Gauge,
        Histogram,
        generate_latest,
    )

    registry = CollectorRegistry()
    duration = Histogram(
        "rank_request_seconds", "Elapsed request seconds", ["route", "status"], registry=registry
    )
    app.state.service.stage_timer = Histogram(
        "rank_stage_seconds", "Rank processing time", ["stage"], registry=registry
    )
    app.state.service.channel_counts = Histogram(
        "rank_channel_hits",
        "Candidate IDs by recall channel",
        ["channel"],
        buckets=(0, 10, 50, 100, 150, 200, 300, 500),
        registry=registry,
    )
    app.state.search_hits = Histogram(
        "rank_search_results",
        "Eligible products per request",
        buckets=(0, 1, 5, 10, 20, 50, 100, 500),
        registry=registry,
    )
    app.state.search_strategy = Histogram(
        "rank_search_strategy_seconds",
        "Search latency by release",
        ["strategy", "traffic"],
        registry=registry,
    )
    app.state.event_lag = Histogram(
        "rank_event_lag_seconds",
        "Event ingestion delay",
        buckets=(1, 10, 60, 600, 3600),
        registry=registry,
    )
    app.state.variants = Histogram(
        "rank_recommended_items", "Items by experiment variant", ["variant"], registry=registry
    )
    provider = TracerProvider()
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    tracer = provider.get_tracer("aislerank")

    shared = bool(app.state.settings.postgres_dsn)
    if shared:
        oldest = Gauge("rank_outbox_oldest_seconds", "Oldest pending event", registry=registry)
        dead = Gauge("rank_outbox_dead", "Dead letters", registry=registry)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        if shared:
            from sqlalchemy import text

            with app.state.service.feedback.engine.connect() as db:
                age, count = db.execute(
                    text("""
                    select coalesce(extract(epoch from now())-min(a.received),0),
                     (select count(*) from rank_outbox where dead)
                    from rank_outbox o join rank_activity a using(id) where o.sent is null
                """)
                ).one()
            oldest.set(age)
            dead.set(count)
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = perf_counter()
        with tracer.start_as_current_span(
            "rank", context=extract(request.headers), kind=SpanKind.SERVER
        ) as span:
            response = await call_next(request)
            route = getattr(request.scope.get("route"), "path", "unknown")
            span.update_name(route)
            span.set_attribute("http.response.status_code", response.status_code)
            span.set_attribute("request.id", response.headers.get("x-request-id", ""))
            span.set_attribute("gateway.id", request.headers.get("x-gateway-request-id", "")[:64])
            duration.labels(route, response.status_code).observe(perf_counter() - start)
            return response
