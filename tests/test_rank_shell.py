"""Verify only the Rank HTTP shell and published contract, not learning algorithms."""

import pytest
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.main import create_app


@pytest.fixture
def client():
    with TestClient(create_app(Settings(_env_file=None, environment="test"))) as session:
        yield session


def test_health_reports_tfidf_without_loading_catalog_and_traces_requests(client):
    first = client.get("/healthz")
    second = client.get("/healthz")
    assert first.status_code == 200
    assert first.json()["service"] == "AisleRank"
    assert first.json()["implementation"] == "tfidf"
    assert first.json()["catalog_ready"] is False
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]


@pytest.mark.parametrize(
    "path,status",
    [
        ("/v1/products/search?q=headphones", 503),
        ("/v1/products/search?q=headphones&max_price=0&currency=USD", 503),
        ("/v1/products/fixture:001", 503),
        ("/v1/recommendations?user_id=example", 501),
    ],
)
def test_unconfigured_catalog_and_pending_recommendations_are_distinct(client, path, status):
    response = client.get(path)
    assert response.status_code == status
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


@pytest.mark.parametrize(
    "query",
    [
        "",
        "q=%20%20",
        "q=x&top_k=0",
        "q=x&top_k=51",
        "q=x&max_price=-1&currency=USD",
        "q=x&max_price=50",
        "q=x&max_price=nan&currency=USD",
        "q=x&currency=usd",
        "q=x&page=0",
        "q=x&per_group_limit=0",
        "q=x&sort=unknown",
        "q=x&sort=price_asc",
        "q=x&min_rating=6",
    ],
)
def test_invalid_contracts_fail_before_service_execution(client, query):
    response = client.get(f"/v1/products/search?{query}")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_openapi_exposes_the_agreed_routes_and_placeholder_errors(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/products/search" in paths
    assert "501" in paths["/v1/products/search"]["get"]["responses"]


def test_docs_can_be_disabled():
    with TestClient(create_app(Settings(_env_file=None, docs_enabled=False))) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404


def test_unexpected_failure_is_traced_without_exposing_exception_text(client):
    class BrokenService:
        def search_products(self, request):
            raise RuntimeError("sensitive-provider-detail")

    client.app.state.service = BrokenService()
    response = client.get("/v1/products/search?q=x")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert "sensitive-provider-detail" not in response.text
