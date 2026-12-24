import json
import time
from contextlib import closing
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.data.incremental import pin, publish
from aislerank.data.index import build
from aislerank.main import create_app
from aislerank.ranking.feedback import train
from aislerank.recommendation.policy import explore, history
from aislerank.recommendation.recommender import Feedback
from aislerank.retrieval.rewrite import mine
from aislerank.schemas.catalog import RecommendationRequest
from aislerank.services.products import ProductService


@pytest.fixture
def source(tmp_path):
    file = tmp_path / "meta_Appliances.jsonl"
    file.write_text(
        "\n".join(
            json.dumps(dict(parent_asin=str(i), title="Electric guitar", price=10 + i))
            for i in range(12)
        )
    )
    return file


def test_reformulation_and_filters(source, tmp_path):
    cfg = Settings(catalog_path=source, feedback_db=tmp_path / "f")
    with TestClient(create_app(cfg)) as client:
        catalog = client.get("/readyz").json()["catalog"]
    rows = [
        (u, t, q, not ok, ok)
        for u in range(4)
        for t, q, ok in [(1, "guitra", False), (2, "guitar", True)]
    ]
    rules = mine(rows)
    assert rules["rules"] == {"guitra": "guitar"}
    assert not mine(rows[:2])["rules"]
    file = tmp_path / "rules.json"
    file.write_text(json.dumps(dict(catalog=catalog, **rules)))
    cfg.query_rules = file
    with TestClient(create_app(cfg)) as client:
        data = client.get("/v1/products/search?q=guitra&currency=USD&max_price=11").json()
        assert data["query"] == "guitra" and len(data["items"]) == 2
        assert client.get("/v1/products/suggestions?q=g").json()["suggestions"][0] == "guitar"


def test_replica_release(source, tmp_path):
    file = tmp_path / "index.db"
    build([source], file)
    root = tmp_path / "release"
    base = publish(root, file)["catalog"]
    cfg = Settings(
        engine="indexed",
        replica_root=root,
        replica_number=1,
        feedback_db=tmp_path / "f",
        explore="thompson",
    )
    with TestClient(create_app(cfg)) as client:
        assert client.get("/readyz").json()["catalog"] == base
        changes = tmp_path / "batch"
        changes.write_text(
            json.dumps(dict(base=base, op="delete", dataset=source.name, record_id="1"))
        )
        new = publish(root, changes=changes)
        assert client.get("/readyz").json()["catalog"] == new["catalog"]
        assert client.get("/v1/products/0").status_code == 404
        items = client.get("/v1/recommendations?user_id=guest&top_k=3").json()["items"]
        assert len(items) == 3 and all(p["product_id"] != "0" for p in items)
        assert client.get("/v1/products/11").status_code == 200
        with pytest.raises(ValueError):
            publish(root, changes=changes)
        assert pin(root, 0).parent.name == new["catalog"]
        publish(root, rollback=True)
        assert client.get("/v1/products/0").status_code == 200


def test_debias_and_profile(tmp_path):
    with closing(Feedback(tmp_path / "db").connect()) as db:
        for i in range(40):
            for pos, kind in [(1, "impression"), (2, "impression"), (2, "click")]:
                key = f"{i}:{pos}:{kind}"
                db.execute(
                    "insert into events values(?,?,?,?,?,?,?)",
                    (key, "v", str(pos), kind, i * 2000, str(i), pos),
                )
                db.execute(
                    "insert into search_features values(?,?,?,?,?)",
                    (key, "c", "d", str(pos), json.dumps([pos, 0, 0, 0, 0])),
                )
        report = train(db, "c", tmp_path / "weights", 100000, debias=True)
        assert report["published"] and report["pair_accuracy"] == report["baseline_accuracy"] == 1
    row = ("1", "a", "click", 3601, 3602)
    weights, ctr = history(
        [row, row, ("2", "b", "cart", 200, 4300), ("3", "c", "cart", 4500, 5200)], 4800
    )
    assert list(weights) == ["a"] and ctr == 1


def test_recommendation_paths(tmp_path, source):
    cfg = Settings(
        catalog_path=source, feedback_db=tmp_path / "db", realtime_profile=True, explore="ucb"
    )
    service = ProductService(cfg)
    service._ensure_loaded()
    with closing(service.feedback.connect()) as db, db:
        db.execute("insert into events values('1','user','0','click',?,'r',1)", (int(time.time()),))
    service.policy.generated = dict(
        catalog=service._catalog_id, neighbors={"0": ["11", "0", "missing"]}
    )
    cards = service.recommend_products(RecommendationRequest(user_id="user", top_k=4)).items
    assert len({p.product_id for p in cards}) == 4 and all(p.product_id != "0" for p in cards)
    pool = [SimpleNamespace(product_id=str(i)) for i in range(20)]
    for policy in ("ucb", "thompson"):
        assert (
            explore(pool, 5, {str(i): (30, 3) for i in range(19)}, policy, 1)[-1].product_id == "19"
        )


def test_shadow_and_catalog_order(tmp_path, source, caplog):
    from aislerank.data.catalog import load_catalog
    from aislerank.recommendation.policy import identity

    other = tmp_path / "meta_All_Beauty.jsonl"
    other.write_text(json.dumps(dict(parent_asin="new", title="Perfume")))
    key = identity(load_catalog(other) + load_catalog(source))
    file = tmp_path / "recall.json"
    file.write_text(json.dumps(dict(catalog=key, neighbors={"0": ["new"]})))
    cfg = Settings(
        catalog_paths=[source, other],
        feedback_db=tmp_path / "db",
        generative_path=file,
        recommendation_shadow=True,
    )
    caplog.set_level("INFO", logger="aislerank")
    with TestClient(create_app(cfg)) as client:
        result = client.get("/v1/recommendations?user_id=test&top_k=3")
        assert result.status_code == 200
        assert result.headers["X-Rank-Variant"] == "hybrid"
        assert "recommend_shadow version=hybrid-" in caplog.text
        assert client.app.state.service.policy.catalog_alias == key
