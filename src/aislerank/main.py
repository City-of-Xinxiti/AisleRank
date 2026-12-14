"""Application shell; constructing it never loads data or calls external services."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from aislerank import __version__
from aislerank.api.routes import router
from aislerank.config import Settings
from aislerank.http import configure_logging, install_http_handlers
from aislerank.schemas.common import ErrorResponse, HealthResponse
from aislerank.services.products import ProductService


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app):
        service = app.state.service
        if settings.engine == "indexed" and settings.vector_root:
            service._ensure_loaded()
        try:
            yield
        finally:
            vectors = getattr(service._retriever, "vectors", None)
            if vectors:
                vectors.pool.shutdown(wait=True)

    app = FastAPI(
        lifespan=lifespan,
        title="AisleRank",
        version=__version__,
        description="Product search, feedback and recommendations.",
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings
    app.state.service = ProductService(settings)
    install_http_handlers(app, configure_logging(settings.log_level))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Request-ID"],
    )

    @app.get("/healthz", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        # Process liveness only; does not mean an index/model/business flow is ready.
        service = app.state.service
        return HealthResponse(
            service="AisleRank",
            version=__version__,
            implementation=settings.engine,
            catalog_ready=service.ready,
            record_count=service.record_count,
        )

    app.include_router(
        router,
        prefix="/v1",
        responses={
            422: {"model": ErrorResponse, "description": "Invalid API request"},
            404: {"model": ErrorResponse, "description": "Unknown product"},
            503: {
                "model": ErrorResponse,
                "description": "Catalog is not configured or cannot load",
            },
        },
    )
    if settings.metrics_enabled:
        from aislerank.observability import instrument

        instrument(app, settings.otlp_endpoint)
    return app


app = create_app()
