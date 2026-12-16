"""Search behavior on declared engineering fixtures, not a real relevance benchmark."""

import json

import pytest
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.main import create_app
from aislerank.retrieval.tfidf import TfidfRetriever
from aislerank.schemas.catalog import Product


def product(product_id, title, **fields):
    return Product(
        product_id=product_id,
        title=title,
        source={"dataset": "fixture", "record_id": product_id},
        **fields,
    )


def test_retrieval_uses_descriptions_and_features_but_not_price_or_rating():
    retriever = TfidfRetriever()
    retriever.fit(
        [
            product("guitar", "Acoustic Guitar", price=499, average_rating=4.9),
            product("microphone", "Studio equipment", description=["USB microphone"]),
            product("headphones", "Travel audio", features=["Active noise cancelling headphones"]),
        ]
    )
    assert [item.product_id for item in retriever.search("microphone")] == ["microphone"]
    assert [item.product_id for item in retriever.search("headphones noise")] == ["headphones"]
    assert retriever.search("499") == []
    assert retriever.search("dishwasher") == []
    assert retriever.search("the and") == []
    assert retriever.search(" ") == []


def test_fit_reset_empty_corpus_and_duplicate_ids_keep_exact_record_indices():
    retriever = TfidfRetriever()
    with pytest.raises(RuntimeError):
        retriever.search("guitar")
    retriever.fit([product("same", "Guitar"), product("same", "Guitar")])
    matches = retriever.search("GUITAR", top_k=None)
    assert [item.row_index for item in matches] == [0, 1]
    assert all(item.score > 0 for item in matches)
    assert len(retriever.search("guitar", top_k=1)) == 1
    with pytest.raises(ValueError):
        retriever.search("guitar", top_k=0)
    retriever.fit([product("stop", "the and")])
    assert retriever.search("guitar") == []
    retriever.fit([])
    assert retriever.search("guitar") == []


def client_for(tmp_path, records):
    path = tmp_path / "meta_fixture.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    return TestClient(create_app(Settings(_env_file=None, catalog_path=path)))


def test_catalog_price_currencies(tmp_path):
    records = [
        dict(parent_asin="x", title="Guitar", price=40),
        dict(parent_asin="y", title="Guitar", currency="USD"),
    ]
    with client_for(tmp_path, records) as client:
        result = client.get("/v1/products/search?q=guitar").json()
        assert result["price_currencies"] == []
        assert len(result["items"]) == 2
    records.extend(
        dict(parent_asin=str(i), title="Guitar", price=i, currency=currency)
        for i, currency in enumerate(["JPY", "CNY", "CNY"])
    )
    with client_for(tmp_path, records) as client:
        for path in ("/v1/products/search?q=guitar", "/v1/recommendations?user_id=a"):
            assert client.get(path).json()["price_currencies"] == ["CNY", "JPY"]


def test_group_limit_refills_page_and_expansion_preserves_filters_and_pagination(tmp_path):
    records = [
        {"parent_asin": "A", "title": "Acoustic guitar", "price": 20 + index, "currency": "USD"}
        for index in range(6)
    ] + [
        {"parent_asin": "B", "title": "Electric guitar", "price": 22, "currency": "USD"},
        {"parent_asin": "C", "title": "Guitar instrument", "price": 22, "currency": "USD"},
        {"parent_asin": "D", "title": "Guitar instrument", "price": 200, "currency": "USD"},
    ]
    with client_for(tmp_path, records) as client:
        assert client.get("/healthz").json()["catalog_ready"] is False
        params = {"q": "guitar", "top_k": 4, "max_price": 50, "currency": "USD"}
        response = client.get("/v1/products/search", params=params)
        assert response.status_code == 200
        body = response.json()
        assert len(body["items"]) == 4  # Fill from other groups instead of returning only A.
        assert [item["product_id"] for item in body["items"]].count("A") == 2
        assert {item["product_id"] for item in body["items"]} == {"A", "B", "C"}
        assert body["total_matches"] == 8
        assert body["total_groups"] == 3
        assert body["visible_total"] == 4
        assert body["has_more"] is False
        assert (
            next(group for group in body["groups"] if group["product_id"] == "A")["total_matches"]
            == 6
        )
        expanded = client.get("/v1/products/search", params={**params, "group_id": "A"}).json()
        assert len(expanded["items"]) == 4
        assert expanded["has_more"] is True
        more = client.get(
            "/v1/products/search", params={**params, "group_id": "A", "page": 2}
        ).json()
        assert len(more["items"]) == 2
        assert more["has_more"] is False
        assert not (
            {item["source"]["record_id"] for item in expanded["items"]}
            & {item["source"]["record_id"] for item in more["items"]}
        )
        assert all(item["price"] <= 50 for item in more["items"])
        assert client.get("/healthz").json()["catalog_ready"] is True


def test_budget_is_applied_before_top_k_and_unknown_values_cannot_pass(tmp_path):
    records = [
        {"parent_asin": f"expensive-{index}", "title": "Guitar", "price": 100, "currency": "USD"}
        for index in range(20)
    ]
    records += [
        {"parent_asin": "unknown-price", "title": "Guitar", "currency": "USD"},
        {"parent_asin": "unknown-currency", "title": "Guitar", "price": 10},
        {"parent_asin": "other-currency", "title": "Guitar", "price": 10, "currency": "CNY"},
        {"parent_asin": "eligible", "title": "Guitar", "price": 10, "currency": "USD"},
    ]
    with client_for(tmp_path, records) as client:
        body = client.get(
            "/v1/products/search",
            params={"q": "guitar", "top_k": 1, "max_price": 20, "currency": "USD"},
        ).json()
        assert [item["product_id"] for item in body["items"]] == ["eligible"]
        assert client.get("/v1/products/search?q=unmatchedword").json()["items"] == []


def test_rating_filter_sort_modes_and_exact_source_detail(tmp_path):
    records = [
        {
            "parent_asin": "A",
            "title": "Guitar first",
            "price": 30,
            "currency": "USD",
            "average_rating": 4.2,
            "rating_number": 2000,
        },
        {
            "parent_asin": "A",
            "title": "Guitar second",
            "price": 20,
            "currency": "USD",
            "average_rating": 4.8,
            "rating_number": 20,
        },
        {"parent_asin": "B", "title": "Guitar unknown price", "average_rating": 4.9},
    ]
    with client_for(tmp_path, records) as client:
        cheapest = client.get("/v1/products/search?q=guitar&sort=price_asc&currency=USD").json()
        assert [item["price"] for item in cheapest["items"]] == [20, 30]
        rated = client.get("/v1/products/search?q=guitar&sort=rating_desc&min_rating=4.5").json()
        assert [item["average_rating"] for item in rated["items"]] == [4.9, 4.8]
        detail = client.get(
            "/v1/products/A",
            params={"source_dataset": "meta_fixture.jsonl", "source_record_id": "2"},
        ).json()
        assert detail["item"]["title"] == "Guitar second"
        assert detail["item"]["price"] == 20
        assert detail["item"]["rating_number"] == 20
        assert client.get("/v1/products/unknown").status_code == 404
        assert client.get("/v1/products/A?source_record_id=2").status_code == 422
        assert (
            client.get(
                "/v1/products/A?source_record_id=99&source_dataset=meta_fixture.jsonl"
            ).status_code
            == 404
        )


@pytest.mark.parametrize(
    "query", ["未知词汇", "headphones must support surround", "headphones under 50"]
)
def test_unsupported_query_understanding_is_explicit(tmp_path, query):
    with client_for(tmp_path, [{"parent_asin": "P", "title": "Headphones"}]) as client:
        assert client.get("/v1/products/search", params={"q": query}).status_code == 422


def test_configured_bad_catalog_is_service_failure_not_empty_search(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text("not json", encoding="utf-8")
    with TestClient(create_app(Settings(_env_file=None, catalog_path=path))) as client:
        response = client.get("/v1/products/search?q=guitar")
        assert response.status_code == 503
        assert "items" not in response.json()
