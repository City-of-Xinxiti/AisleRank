import json

import pytest
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.main import create_app


@pytest.fixture
def settings(tmp_path):
    catalog = tmp_path / "meta.jsonl"
    catalog.write_text(
        "\n".join(
            json.dumps(dict(parent_asin=i, title=t))
            for i, t in [
                ("A", "Wireless microphone"),
                ("B", "Microphone stand"),
                ("C", "Microphone, not wireless"),
                ("D", "Acoustic guitar"),
                ("E", "Guitar strings"),
            ]
        )
    )
    events = tmp_path / "events.jsonl"
    events.write_text(
        "\n".join(
            json.dumps(dict(user_id=u, product_id=i, rating=5))
            for u, i in [
                ("alice", "D"),
                ("bob", "D"),
                ("bob", "E"),
                ("eve", "B"),
                ("ann", "B"),
                ("joe", "B"),
            ]
        )
    )
    return Settings(
        _env_file=None,
        catalog_path=catalog,
        review_events=events,
        feedback_db=tmp_path / "feedback.db",
    )


@pytest.mark.parametrize("engine", ["tfidf", "bm25", "hybrid"])
def test_bilingual_constraints(settings, engine):
    settings.engine = engine
    with TestClient(create_app(settings)) as client:

        def search(q):
            return [
                p["product_id"]
                for p in client.get("/v1/products/search", params={"q": q}).json()["items"]
            ]

        assert search("麦克风必须无线") == search("microphone must be wireless") == ["A"]
        assert search("吉他") == ["D"]
        assert search("吉他弦") == ["E"]
        assert search("木吉他")[0] == "D"


def test_intent_switch_and_anc(settings):
    with settings.catalog_path.open("a") as f:
        for key, title in [
            ("P", "Milk Frothing Pitcher for Coffee Maker"),
            ("F", "Coffee maker filter paper"),
            ("G", "Headphones with ANC"),
            ("H", "Headphones"),
            ("I", "Skin wound cleanser"),
            ("J", "Facial cleanser"),
        ]:
            f.write("\n" + json.dumps(dict(parent_asin=key, title=title)))
    with TestClient(create_app(settings)) as client:

        def search(q):
            return client.get("/v1/products/search", params={"q": q}).json()

        missing = search("咖啡机")
        assert missing["total_matches"] == 0 and "咖啡滤纸" in missing["suggestions"]
        assert search("咖啡滤纸")["items"][0]["product_id"] == "F"
        assert [i["product_id"] for i in search("洗面奶")["items"]] == ["J"]
        assert [i["product_id"] for i in search("headphones must support ANC")["items"]] == ["G"]
        assert len(search("耳机不要求降噪")["items"]) == 2
        assert (
            "咖啡滤纸"
            in client.get("/v1/products/suggestions", params={"q": "咖啡"}).json()["suggestions"]
        )


def test_multichannel_feedback(settings):
    settings.multi_interest_percent = 100
    with TestClient(create_app(settings)) as client:
        event = dict(
            event_id="v4",
            request_id="r",
            user_id="new",
            kind="view",
            position=1,
            product_id="D",
            event_time=100,
            experiment="local",
        )
        assert client.post("/v1/events", json=event).json()["recorded"]
        response = client.get("/v1/recommendations", params={"user_id": "new"})
        assert response.headers["X-Rank-Variant"] == "multi_interest"
        assert "D" not in [p["product_id"] for p in response.json()["items"]]
        assert (
            client.get("/v1/products/search", params={"q": "吉他", "user_id": "new"}).json()[
                "items"
            ][0]["product_id"]
            == "D"
        )


def test_history_feedback_and_replay(settings):
    with TestClient(create_app(settings)) as client:

        def ids(user):
            body = client.get("/v1/recommendations", params={"user_id": user}).json()
            return [p["product_id"] for p in body["items"]]

        assert ids("new")[0] == "B"
        assert ids("alice")[0] == "E"
        assert "D" not in ids("alice")
        data = dict(
            user_id="new",
            event_id="1",
            request_id="view",
            position=1,
            kind="impression",
            product_id="D",
        )
        assert client.post("/v1/events", json=data).json()["recorded"]
        assert ids("new")[0] == "B"
        data.update(event_id="2", kind="favorite")
        assert client.post("/v1/events", json=data).json()["recorded"]
        assert not client.post("/v1/events", json=data).json()["recorded"]
        assert ids("new")[0] == "E"
        assert "D" not in ids("new")
        assert ids("other")[0] == "B"
        assert client.post("/v1/events", json={**data, "product_id": "unknown"}).status_code == 404


def test_category_and_accessory_have_different_intents(settings):
    with TestClient(create_app(settings)) as client:

        def top(q):
            return client.get("/v1/products/search", params={"q": q}).json()["items"][0][
                "product_id"
            ]

        assert top("吉他") == "D"
        assert top("吉他弦") == "E"
        assert top("guiter") == "D"


def test_cache_keys_and_fallback(settings, monkeypatch):
    fake = pytest.importorskip("fakeredis")
    import redis

    store = fake.FakeRedis()
    monkeypatch.setattr(redis.Redis, "from_url", lambda *a, **kw: store)
    settings.redis_url = "redis://localhost"
    with TestClient(create_app(settings)) as client:
        url = "/v1/products/search?q=guitar"
        first = client.get(url).json()
        assert first["items"]
        assert client.get(url).json() == first
        assert store.dbsize() == 1
        assert client.get(url + "&page=2").json()["items"] == []
        assert store.dbsize() == 2

        def fail(*args):
            raise redis.ConnectionError()

        monkeypatch.setattr(store, "get", fail)
        assert client.get(url).json() == first


def test_recommendation_rollout(settings):
    settings.itemcf_percent = 100
    with TestClient(create_app(settings)) as client:
        result = client.get("/v1/recommendations?user_id=alice")
        assert result.headers["X-Rank-Variant"] == "itemcf"
        assert result.json()["items"][0]["product_id"] == "E"
