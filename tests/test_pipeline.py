import json
from pathlib import Path

import pytest

from aislerank.config import Settings
from aislerank.evaluation.funnel import capture, explain
from aislerank.retrieval.budget import allocate
from aislerank.schemas.catalog import SearchRequest
from aislerank.schemas.retrieval import Candidate
from aislerank.services.products import ProductService
from aislerank.services.releases import assignments


def test_layers():
    specs = [
        dict(
            id="a",
            layer="recommendation",
            variants={"itemcf": 100, "hybrid": 0},
            whitelist={"u": "hybrid"},
            end=10,
        ),
        dict(id="b", layer="design", variants={"blue": 100}),
    ]
    cfg = Settings(experiments=specs)
    assert assignments("u", cfg.experiments, 5) == {"a": "hybrid", "b": "blue"}
    assert assignments("x", cfg.experiments, 5) == {"a": "itemcf", "b": "blue"}
    assert assignments("x", cfg.experiments, 10) == {"b": "blue"}
    with pytest.raises(ValueError):
        Settings(experiments=[*specs, {**specs[0], "id": "c"}])


def test_reallocate():
    hits = [Candidate(row_index=i, product_id=str(i), score=1) for i in range(6)]
    for mode in ["equal", "rules", "learned"]:
        assert allocate(
            {"bm25": hits[:1], "vector": hits}, 4, mode, {"bm25": 10, "vector": 1}
        ) == set(range(4))


@pytest.mark.parametrize("engine", ["hybrid", "indexed"])
def test_funnel(tmp_path: Path, engine):
    from aislerank.data.index import build

    path = tmp_path / "meta_Appliances.jsonl"
    path.write_text(
        "".join(
            json.dumps(dict(parent_asin=str(i), title=t, price=50 + i)) + "\n"
            for i, t in enumerate(
                ["Acoustic guitar", "Guitar strings compatible with AB123", "Electric guitar"]
            )
        )
    )
    db = tmp_path / "index.db"
    if engine == "indexed":
        build([path], db)
    svc = ProductService(
        Settings(
            engine=engine,
            index_path=db,
            catalog_path=path,
            graph_enabled=engine == "hybrid",
            feedback_db=tmp_path / "f.db",
        )
    )
    request = SearchRequest(query="guitar")
    baseline = svc.search_products(request)
    with capture() as report:
        assert svc.search_products(request) == baseline
    assert report["stages"][-1]["count"] == 2
    assert explain(report, "0")[-1][0] == "page"
    if engine == "hybrid":
        assert report["excluded"]["1"] == "relation"
        assert svc._retriever.graph.links["fits", "ab123"][0][0] == 1
