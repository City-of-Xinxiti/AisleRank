import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.data.incremental import pin, publish
from aislerank.data.index import build
from aislerank.evaluation import blind
from aislerank.services.releases import assignments
from aislerank.services.rollout import eligible, evaluate


def test_independent_grades(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK_REVIEW_SECRET", "t" * 32)
    tokens = {k: k * 16 for k in ("a", "b", "judge")}
    (tmp_path / "comparison.json").write_text('{"base":{"catalog":"one"}}')

    def row(q="guitar", split="test"):
        return (
            json.dumps(
                dict(
                    q=q,
                    key=json.dumps(["item", "shop", "1"]),
                    catalog="one",
                    title="Acoustic guitar",
                    split=split,
                )
            )
            + "\n"
        )

    path = tmp_path / "pool.jsonl"
    path.write_text(row() + row(split="train"))
    with pytest.raises(ValueError):
        blind.queue(tmp_path)
    path.write_text(row())
    with TestClient(blind.create(tmp_path, tokens)) as client:

        def auth(r):
            return {"X-Review": tokens[r]}

        assert client.get("/next").status_code == 403
        assert client.get("/").status_code == 200
        key = client.get("/next", headers=auth("a")).json()["key"]

        def grade(role, score):
            return client.post(
                "/grade", headers=auth(role), json=dict(key=key, grade=score, evidence="title")
            ).status_code

        assert grade("a", 1) == grade("a", 1) == 200
        assert grade("a", 2) == grade("judge", 2) == 409
        assert client.get("/next", headers=auth("b")).json()["votes"] is None
        assert grade("b", 3) == 200
        with pytest.raises(ValueError):
            blind.export(tmp_path)
        assert client.get("/stats", headers=auth("judge")).json()["agreement"] == 0
        assert grade("judge", 3) == 200
    pool = blind.export(tmp_path)
    assert blind.verify(pool)["stats"]["kappa"] == 0
    assert blind.agreement([(1, 1), (2, 2)])["kappa"] == 1
    with pytest.raises(ValueError):
        blind.verify(dict(pool, catalog="other"))


def test_gate_identity():
    def item(line):
        return dict(product_id="p", source=dict(dataset="d", record_id=line))

    def search(name, q):
        order = ["1", "2"] if name == "candidate" else ["2", "1"]
        return dict(catalog_id="v", strategy=name, items=list(map(item, order))), 125

    pool = dict(
        format=2,
        catalog="v",
        source="independent_human",
        grades={
            str(i): {"3": [blind.item_key(item("1"))], "0": [blind.item_key(item("2"))]}
            for i in range(30)
        },
    )
    assert eligible(evaluate(pool, search))
    del pool["grades"]["1"]["0"]
    assert not eligible(evaluate(pool, search))


def test_shared_buckets():
    cfg = Settings(
        experiments=[
            dict(
                id="s",
                layer="search",
                variants=dict(candidate=50, base=50),
                whitelist={"guest": "candidate"},
                end=100,
            )
        ]
    )
    assert [assignments(k, cfg.experiments, 4)["s"] for k in ["a", "b", "visitor-1", "guest"]] == [
        "candidate",
        "candidate",
        "base",
        "candidate",
    ]
    assert not assignments("a", cfg.experiments, 100)


def test_intervals():
    pytest.importorskip("sqlalchemy")
    from aislerank.commerce.auction import interval

    assert interval(10, 3, 0, 0) == (None, None)
    lo, hi = interval(100, 0, 100, 0)
    assert lo < 0 < hi and lo == pytest.approx(-hi)
    lo, hi = interval(100, 75, 100, 20)
    assert 0 < lo < 0.55 < hi < 1


@pytest.fixture
def catalog(tmp_path):
    src = tmp_path / "meta_Appliances.jsonl"
    src.write_text(
        "".join(
            json.dumps(dict(title=f"Guitar acoustic {i}", parent_asin=f"i{i}", price=i + 1)) + "\n"
            for i in range(8)
        )
    )
    base = tmp_path / "index.db"
    build([src], base)
    return base


def test_dense_sync(tmp_path, monkeypatch, catalog):
    pytest.importorskip("faiss")
    from aislerank.data import vector_build
    from aislerank.retrieval import multilingual
    from aislerank.retrieval.catalog_vectors import Channel

    calls = []

    class CPU:
        cls = False

        def __init__(self, path):
            pass

        def encode(self, texts):
            calls.extend(texts)
            return np.eye(384, dtype="f")[[sum(t.encode()) % 384 for t in texts]]

    monkeypatch.setattr(multilingual, "Multilingual", CPU)
    monkeypatch.setattr(vector_build, "fingerprint", lambda path: "v")
    import aislerank.retrieval.catalog_vectors as cv

    monkeypatch.setattr(cv, "fingerprint", lambda path: "v")
    monkeypatch.setattr(cv, "Multilingual", CPU)
    root = tmp_path / "replicas"
    vectors = tmp_path / "vectors"
    prev = publish(root, catalog, vector_root=vectors)["catalog"]
    with closing(sqlite3.connect(pin(root, 0))) as db:
        body = json.loads(db.execute("select body from payload where id=2").fetchone()[0])
    body["title"] = "Unique new title"
    file = tmp_path / "change"
    file.write_text(
        "\n".join(
            json.dumps(
                dict(
                    base=prev, op=op, record_id=line, dataset="meta_Appliances.jsonl", product=body
                )
            )
            for op, line in [("delete", "1"), ("upsert", "2")]
        )
    )
    calls.clear()
    with pytest.raises(ValueError):
        publish(root, changes=file)
    key = publish(root, changes=file, vector_root=vectors)["catalog"]
    assert calls.count("Unique new title") == 2
    assert "Guitar acoustic 3" not in calls
    model = Channel(vectors, tmp_path / "multilingual", key, 7)
    np.testing.assert_allclose(
        model.index.reconstruct(0), CPU(None).encode(["Guitar acoustic 7"])[0]
    )
    assert publish(root, rollback=True)["catalog"] == prev


def test_matching(catalog, tmp_path):
    pytest.importorskip("torch")
    from aislerank.retrieval.matching import build
    from aislerank.schemas.catalog import SearchRequest
    from aislerank.services.products import ProductService

    root = tmp_path / "models"
    build(catalog, root)
    for modes in [["splade"], ["colbert"], ["splade", "colbert"]]:
        s = ProductService(
            Settings(
                engine="indexed",
                matching_root=root,
                matching_modes=modes,
                index_path=catalog,
                feedback_db=tmp_path / "feedback",
            )
        )
        items = s.search_products(SearchRequest(query="guitar", max_price=3, currency="USD")).items
        assert items and all(p.price <= 3 for p in items)
        assert set(s._retriever.matching.search("guitar")) == set(modes)


def test_graph_and_heads():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pandas")
    from scipy import sparse

    from aislerank.evaluation.attribute_graph import aggregate
    from aislerank.evaluation.multitask import Multi
    from aislerank.recommendation.policy import predict

    a = sparse.csr_matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype="f")
    for kind in ("sage", "pin"):
        z = aggregate(a, np.eye(3, dtype="f"), kind)
        assert np.linalg.norm(z[2]) == pytest.approx(1)
    for kind in ("separate", "ple", "mmoe", "esmm"):
        model = Multi(kind, 4)
        x = torch.arange(20).reshape(2, 10)
        expected = model(x).detach().numpy()
        expected[:, 1] = np.minimum(expected[:, 1], expected[:, 0])
        state = {k: v.numpy() for k, v in model.state_dict().items()}
        actual = np.stack(predict(dict(kind=kind, weights=state), x.numpy()), 1)
        np.testing.assert_allclose(expected, actual, atol=1e-5)


def test_gate_replays_signed_search(monkeypatch):
    import httpx

    from aislerank.evaluation.promotion import compare

    item = {"product_id": "apple", "source": {"dataset": "test", "record_id": "7"}}
    other = {**item, "product_id": "banana"}
    group = {"3": [blind.item_key(item)], "0": [blind.item_key(other)]}
    pool = dict(
        catalog="v",
        format=2,
        source="independent_human",
        grades={f"q{i}": group for i in range(30)},
    )
    for k, v in dict(
        REVIEW_SECRET="k" * 32,
        GATEWAY_SECRET="g" * 32,
        BASE_URL="https://base.test",
        CANDIDATE_URL="https://candidate.test",
    ).items():
        monkeypatch.setenv("RANK_" + k, v)
    pool["signature"] = blind.sign(pool)

    def reply(request):
        assert request.headers["x-rank-shadow"] == "1"
        assert request.headers["x-aisle-signature"]
        variant = request.url.host
        return httpx.Response(
            200,
            json=dict(
                catalog_id="v",
                strategy=variant,
                items=[item, other] if variant == "candidate.test" else [other, item],
            ),
        )

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        assert eligible(compare(client, pool))
        pool["source"] = "fixture"
        with pytest.raises(ValueError):
            compare(client, pool)


def test_embedding_shards_reuse_by_source(tmp_path, catalog, monkeypatch):
    from aislerank.data import vector_build
    from aislerank.retrieval import multilingual

    folder = tmp_path / "multilingual"
    (folder / "onnx").mkdir(parents=True)
    (folder / "tokenizer.json").write_text("{}")
    weights = folder / "onnx/model_quantized.onnx"
    weights.write_bytes(b"v1")
    batches = []

    class Encoder:
        def __init__(self, path):
            assert path == folder

        def encode(self, titles):
            batches.append(titles)
            return np.eye(384, dtype="f")[[int(t.split()[-1]) for t in titles]]

    monkeypatch.setattr(multilingual, "Multilingual", Encoder)
    root = tmp_path / "replicas"
    vectors = tmp_path / "vectors"
    previous = publish(root, catalog)["catalog"]
    before = pin(root, 0)
    vector_build.build(before, folder, vectors, cpu=True)
    assert len(batches.pop()) == 8
    with closing(sqlite3.connect(before)) as db:
        item = json.loads(db.execute("select body from payload where id=3").fetchone()[0])
    item["title"] = "Guitar acoustic 42"
    batch = tmp_path / "batch"
    batch.write_text(
        "\n".join(
            json.dumps(
                dict(
                    base=previous,
                    op=op,
                    dataset=item["source"]["dataset"],
                    record_id=line,
                    product=item,
                )
            )
            for op, line in [("delete", "1"), ("upsert", "3")]
        )
    )
    active = publish(root, changes=batch)["catalog"]
    args = (pin(root, 1), folder, vectors, vectors / previous, before)
    vector_build.build(*args, cpu=True)
    block = vectors / active / folder.name
    matrix = np.load(block / json.loads((block / "manifest.json").read_text())["shards"][0])
    assert matrix.argmax(1).tolist() == [7, 1, 42, 3, 4, 5, 6]
    vector_build.build(*args, cpu=True)
    assert batches == [[item["title"]]]
    weights.write_bytes(b"v2")
    with pytest.raises(ValueError, match="Previous embedding mismatch"):
        vector_build.build(*args, cpu=True)


@pytest.mark.parametrize("target", ["dwell_weight", "revenue_weight"])
def test_graph_candidate_and_regression_ranking(tmp_path, catalog, target):
    from aislerank.recommendation.policy import fields
    from aislerank.schemas.catalog import Product
    from aislerank.services.products import ProductService

    with closing(sqlite3.connect(catalog)) as db:
        version = db.execute("select catalog from manifest").fetchone()[0]
        items = [
            Product.model_validate_json(r[0])
            for r in db.execute("select body from payload order by id")
        ]
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps(dict(catalog=version, neighbors={"i0": ["i7", "i0"]})))
    model = tmp_path / "model.json"
    embed = np.zeros((10240, 1))
    embed[fields(items[7], 0, 0)[0]] = 1
    weights = {"embed.weight": embed.tolist()}
    for i in range(4):
        weights[f"experts.{i}.0.weight"] = [[1] + [0] * 9]
        weights[f"experts.{i}.0.bias"] = [0]
        enabled = i == (2 if target == "dwell_weight" else 3)
        weights[f"heads.{i}.weight"] = [[10 if enabled else 0]]
        weights[f"heads.{i}.bias"] = [-5 if enabled else 0]
    model.write_text(
        json.dumps(dict(kind="esmm", catalog=version, dwell_observed=1, weights=weights))
    )
    settings = Settings(
        engine="indexed",
        index_path=catalog,
        graph_rec_path=graph,
        multitask_path=model,
        feedback_db=tmp_path / "db",
    )
    service = ProductService(settings)
    service._ensure_loaded()

    def ranked():
        return [p.product_id for p in service.policy.rank(service, "user", ["i0"], [items[1]], 2)]

    assert ranked() == ["i1", "i7"]
    setattr(settings, target, 1)
    assert ranked() == ["i7", "i1"]
    service.policy.graph["catalog"] = "older"
    assert ranked() == ["i1"]
