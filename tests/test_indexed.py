import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.data.index import build
from aislerank.main import create_app
from aislerank.ranking.feedback import load_weights, pairs, train


@pytest.mark.parametrize("engine", ["hybrid", "indexed"])
def test_amazon_assumed_currency(tmp_path, engine):
    path = tmp_path / "meta_Appliances.jsonl"
    rows = [
        dict(parent_asin="a", title="Wall oven", price=300),
        dict(parent_asin="b", title="Wall oven", price=100),
        dict(parent_asin="c", title="Wall oven", price=50, currency="EUR"),
        dict(parent_asin="d", title="Wall oven"),
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    index = tmp_path / "catalog.db"
    if engine == "indexed":
        build([path], index)
        # Exercise both the original Amazon snapshot and newly imported rows.
        with closing(sqlite3.connect(index)) as db, db:
            db.execute("UPDATE docs SET currency=NULL WHERE parent='b'")
            raw = json.loads(db.execute("SELECT body FROM payload WHERE id=2").fetchone()[0])
            raw.pop("currency_assumed")
            raw["currency"] = None
            db.execute("UPDATE payload SET body=? WHERE id=2", (json.dumps(raw).encode(),))
    cfg = Settings(
        _env_file=None,
        engine=engine,
        catalog_path=path,
        index_path=index,
        feedback_db=tmp_path / "feedback.db",
    )
    with TestClient(create_app(cfg)) as client:
        url = "/v1/products/search?q=oven&sort=price_asc&currency=USD"
        result = client.get(url).json()
        assert result["price_currencies"] == ["EUR", "USD"]
        assert [item["price"] for item in result["items"]] == [100, 300]
        assert all(item["currency_assumed"] for item in result["items"])
        assert client.get(url + "&max_price=100").json()["total_matches"] == 1
        items = client.get("/v1/recommendations?user_id=test").json()["items"]
        assert {p["product_id"] for p in items if p["currency_assumed"]} == {"a", "b"}
        for key, currency, assumed in [("b", "USD", True), ("c", "EUR", False), ("d", None, False)]:
            item = client.get(f"/v1/products/{key}").json()["item"]
            assert (item["currency"], item["currency_assumed"]) == (currency, assumed)


@pytest.fixture
def indexed(tmp_path):
    rows = [
        ("A", "Guitar Strings 6-string acoustic guitar", 12, 4.9),
        ("B", "Acoustic guitar", 100, 4.8),
        ("B", "Beginner Acoustic Guitar", 80, 4.4),
        ("B", "Electric guitar", 120, 4.3),
        ("C", "Guitar", 20, 3.9),
        ("D", "Microphone not wireless", 15, 4.6),
        ("E", "Wireless microphone", 55, 4.8),
        ("F", "Coffee maker filter paper", 5, 4.8),
        ("G", "Black wig", 11, 3.8),
        ("H", "Wig", 7, 4.5),
    ]
    path = tmp_path / "meta.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                dict(
                    parent_asin=i,
                    title=t,
                    price=p,
                    currency="USD",
                    average_rating=r,
                    rating_number=20,
                    images=[{"large": f"https://example.org/{j}.jpg"}],
                    features=["Natural black"] if i == "H" else [],
                )
            )
            for j, (i, t, p, r) in enumerate(rows)
        ),
        encoding="utf8",
    )
    index = tmp_path / "catalog.db"
    build([path], index)
    cfg = Settings(
        _env_file=None, engine="indexed", index_path=index, feedback_db=tmp_path / "events.db"
    )
    with TestClient(create_app(cfg)) as client:
        yield client, cfg


def test_full_path(indexed):
    c, _ = indexed

    def search(q, **params):
        response = c.get("/v1/products/search", params=dict(q=q, **params))
        assert response.status_code == 200
        return response.json()

    assert search("咖啡机")["suggestions"] == ["咖啡滤纸"]
    assert search("咖啡机")["price_currencies"] == ["USD"]
    assert search("咖啡滤纸")["items"][0]["product_id"] == "F"
    assert search("吉他弦")["items"][0]["product_id"] == "A"
    assert search("麦克风必须无线")["items"][0]["product_id"] == "E"
    assert search("麦克风不要无线")["items"][0]["product_id"] == "D"
    assert search("麦克风必须无线", max_price=20, currency="USD")["items"] == []
    assert search("黑色假发", sort="rating_desc")["items"][0]["product_id"] == "H"
    assert search('black " OR ( ) *')["items"] == []
    first = search("吉他", per_group_limit=1, top_k=1, sort="price_asc", currency="USD")
    assert (first["total_matches"], first["visible_total"], first["has_more"]) == (4, 2, True)
    assert first["items"][0]["product_id"] == "C"
    assert search("吉他", min_rating=4.7)["total_matches"] == 1
    result = search("吉他", per_group_limit=1, top_k=1, sort="price_asc", currency="USD", page=2)
    card = result["items"][0]
    assert card["price"] == 80
    assert search("吉他", group_id="B")["visible_total"] == 3
    detail = c.get(
        "/v1/products/B", params={"source_dataset": "meta.jsonl", "source_record_id": "3"}
    ).json()
    for key in ("title", "images", "price", "source"):
        assert detail["item"][key] == card[key]
    assert c.get("/healthz").json()["record_count"] == 10
    assert c.get("/v1/recommendations?user_id=guest").json()["items"]


def test_feedback_attribution(indexed, tmp_path):
    c, cfg = indexed
    result = c.get("/v1/products/search?q=guitar").json()
    catalog = result["catalog_id"]

    def post(kind, key, position, item, line, ts=10):
        event = dict(
            user_id="u",
            product_id=item,
            position=position,
            event_id=key,
            kind=kind,
            event_time=ts,
            request_id="list",
            catalog_id=catalog,
            source_dataset="meta.jsonl",
            source_record_id=line,
            search_query="吉他",
        )
        return c.post("/v1/events", json=event).json()["recorded"]

    assert post("impression", "i", 1, "C", "5")
    assert post("impression", "j", 2, "B", "2")
    assert not post("impression", "j", 2, "B", "2")
    assert post("click", "k", 2, "B", "3")
    with closing(sqlite3.connect(cfg.feedback_db)) as db:
        assert not pairs(db, catalog, 2000)
        assert post("click", "l", 2, "B", "2", 20)
        assert not pairs(db, catalog, 100)
        assert len(pairs(db, catalog, 2000)) == 1
        db.execute("update event_context set experiment='candidate' where id='l'")
        assert not pairs(db, catalog, 2000)
        db.rollback()
        assert not train(db, catalog, tmp_path / "weights.json", 2000)["published"]
        assert not pairs(db, "other", 2000)
    assert all(
        p["product_id"] != "B" for p in c.get("/v1/recommendations?user_id=u").json()["items"]
    )


def test_model_version(tmp_path):
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({"version": 1, "weights": [0] * 5, "catalog": "a"}))
    assert load_weights(path, "a") == [0] * 5
    with pytest.raises(ValueError):
        load_weights(path, "b")


def test_train_and_activate_feedback(indexed, tmp_path):
    client, cfg = indexed
    catalog = client.get("/v1/products/search?q=guitar").json()["catalog_id"]
    output = tmp_path / "model.json"
    with closing(client.app.state.service.feedback.connect()) as db:
        for i in range(30):
            for pos, item, line, kind, feature in [
                (1, "C", "5", "impression", 0),
                (2, "B", "2", "impression", 1),
                (2, "B", "2", "click", 1),
            ]:
                key = f"{i}-{pos}-{kind}"
                db.execute(
                    "insert into events values(?,?,?,?,?,?,?)",
                    (key, "u", item, kind, i, str(i), pos),
                )
                db.execute(
                    "insert into search_features values(?,?,?,?,?)",
                    (key, catalog, "meta.jsonl", line, json.dumps([feature, 0, 0, 0, 0])),
                )
        report = train(db, catalog, output, 3000)
        assert [m["clicks"] for m in report["position_metrics"]] == [0, 30]
        assert report["validation_pairs"] == 6 and report["pair_accuracy"] == 1
    cfg.feedback_model = output
    with TestClient(create_app(cfg)) as live:
        assert live.get("/v1/products/search?q=guitar").status_code == 200
        assert live.app.state.service._retriever.weights[0] > 0


def test_build_failure_keeps_previous_snapshot(indexed, tmp_path):
    _, cfg = indexed
    path = tmp_path / "invalid.jsonl"
    path.write_text("broken")
    with pytest.raises(ValueError):
        build([path], cfg.index_path)
    with TestClient(create_app(cfg)) as live:
        assert live.get("/v1/products/search?q=guitar").json()["total_matches"] == 4


def test_vector_filters_and_explicit_sort(indexed):
    from aislerank.retrieval.indexed import Indexed
    from aislerank.retrieval.query import parse
    from aislerank.schemas.catalog import SearchRequest

    class Vectors:
        calls = 0

        def lookup(self, query, original):
            self.calls += 1
            ids = {i: 1.0 for i in range(1, 11)}
            return None, ids, {"bge": ids, "multilingual": ids}

    _, cfg = indexed
    index = Indexed(cfg.index_path)
    index.vectors = Vectors()

    def search(q, **kwargs):
        return index.search(parse(q), SearchRequest(query=q, **kwargs))[0]

    assert not search("coffee maker")
    assert index.vectors.calls == 0
    assert [r.product_id for r in search("麦克风必须无线")] == ["E"]
    assert not search("wig without black")
    assert [r.product_id for r in search("curly wig", min_rating=3.9)] == ["H"]
    assert not search("wig", currency="USD", max_price=5)
    assert [r.product_id for r in search("wig", sort="price_asc", currency="USD")] == ["H", "G"]
    assert index.vectors.calls == 4


def test_shadow_query_keeps_popularity(indexed):
    client, _ = indexed
    r = client.get("/v1/products/search", params={"q": "吉他"}, headers={"X-Rank-Shadow": "1"})
    assert r.json()["strategy"]
    assert not client.app.state.service._queries


def test_history_fusion():
    from aislerank.recommendation.fusion import recommend

    actual = recommend(
        ["a"], lambda seed: [("b", 0.9)], lambda seed: ["a", "c"], ["a", "b", "d"], 3
    )
    assert actual == ["b", "c", "d"]


def test_natural_constraints():
    from aislerank.retrieval.query import parse

    assert parse("帮我找适合播客的麦克风必须无线").required == ("wireless",)
    assert parse("headphons must not support ANC").excluded == ("noise cancelling",)
    assert parse("适合新手的木吉他").query == "beginner acoustic guitar"


def test_fallback_pin_and_recovery(indexed):
    pytest.importorskip("faiss")
    from aislerank.retrieval.catalog_vectors import SemanticUnavailable

    client, _ = indexed
    service = client.app.state.service
    service._ensure_loaded()
    index = service._retriever

    class Fault:
        def lookup(self, *args):
            raise SemanticUnavailable()

    index.vectors = Fault()
    try:

        def get(**params):
            return client.get("/v1/products/search", params=dict(q="guitar", top_k=1, **params))

        first = get().json()
        token = first["page_strategy"]
        assert token.endswith(".fallback")
        assert get(page_strategy="stale").status_code == 409
        assert get(page_strategy=token.removesuffix(".fallback")).status_code == 503
        second = get(page_strategy=token, page=2).json()
        assert second["page_strategy"] == token
        assert first["items"][0]["source"] != second["items"][0]["source"]
        assert get(page_strategy=token, group_id="B").json()["total_matches"] == 3
    finally:
        index.vectors = None


def test_lazy_pages_preserve_ties():
    import numpy as np

    from aislerank.retrieval.indexed import Hit, quality
    from aislerank.retrieval.postings import Pages, Posting

    rows = [(i, str(i), "guitar", None, None, None, 0.0, 0) for i in range(1, 801)]
    posting = Posting(rows, quality)
    scores = np.array([r[0] % 2 for r in rows])
    pages = Pages(posting, scores, lambda head: head, Hit)
    assert pages[0].row_index == 1
    assert pages.tail is None
    assert [h.row_index for h in pages[:]] == list(range(1, 801, 2)) + list(range(2, 801, 2))


def test_semantic_circuit_and_probe(monkeypatch):
    pytest.importorskip("faiss")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    from aislerank.retrieval import catalog_vectors as cv

    clock = [10.0]
    monkeypatch.setattr(cv, "monotonic", lambda: clock[0])

    class Channel:
        broken = True

        def search(self, q, deep):
            if self.broken:
                raise TimeoutError()
            return None, {1: 1.0}

    reader = cv.CatalogVectors.__new__(cv.CatalogVectors)
    reader.breaker = Lock()
    reader.retry_at = reader.failures = 0
    reader.titles = reader.timer = None
    reader.adaptive = reader.deep_probes = False
    reader.budget = 1
    reader.channels = [Channel(), Channel()]
    with ThreadPoolExecutor(2) as reader.pool:
        for _ in range(3):
            with pytest.raises(cv.SemanticUnavailable):
                reader._lookup("q", "q")
        for channel in reader.channels:
            channel.broken = False
        with pytest.raises(cv.SemanticUnavailable, match="circuit"):
            reader._lookup("q", "q")
        clock[0] += 6
        assert reader._lookup("q", "q")[1] == {1: 2.0}
        assert not reader.failures and not reader.retry_at


def test_review_queue_resume_and_conflict(tmp_path):
    from aislerank.evaluation.review import create_review

    (tmp_path / "comparison.json").write_text('{"base":{"catalog":"v1"}}')
    key = json.dumps(["p", "file", "1"])
    queries = ["吉他", "帮我找吉他"]
    for file, rows in [
        ("runs", [dict(q=q, base=[key], candidate=[]) for q in queries]),
        ("pool", [dict(q=q, split="test", catalog="v1", title="Guitar", key=key) for q in queries]),
    ]:
        (tmp_path / f"{file}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with TestClient(create_review(tmp_path)) as client:
        assert client.get("/next").json()["total"] == 1
        for grade, status in [(3, 200), (3, 200), (0, 409)]:
            assert client.post("/grade", json={"index": 0, "grade": grade}).status_code == status
    assert len((tmp_path / "labels.jsonl").read_text(encoding="utf8").splitlines()) == 2
    with TestClient(create_review(tmp_path)) as client:
        assert client.get("/next").json()["remaining"] == 0
