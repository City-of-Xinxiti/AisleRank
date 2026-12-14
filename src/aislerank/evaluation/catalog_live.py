"""Compare public search results on the same immutable product snapshot."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.main import create_app
from aislerank.retrieval.indexed import expression, terms
from aislerank.retrieval.query import parse

QUERIES = (
    "吉他",
    "吉他弦",
    "吉他品丝",
    "麦克风",
    "麦克风支架",
    "麦克风必须无线",
    "咖啡机",
    "咖啡滤纸",
    "洗面奶",
    "冰箱滤芯",
    "黑色假发",
    "蓝牙耳机",
    "雅马哈吉他",
    "电吉他",
    "洗发水",
)


def measure(path):
    results = {}
    cold = []
    warm = []
    with (
        TemporaryDirectory() as folder,
        closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db,
    ):
        settings = Settings(
            _env_file=None,
            engine="indexed",
            index_path=path,
            feedback_db=Path(folder) / "events.db",
            log_level="ERROR",
        )
        with TestClient(create_app(settings)) as api:
            for q in QUERIES:
                responses = []
                for timings in [cold, warm, warm, warm]:
                    start = perf_counter()
                    res = api.get("/v1/products/search", params={"q": q, "user_id": "local-check"})
                    res.raise_for_status()
                    timings.append(1000 * (perf_counter() - start))
                    responses.append(res.json())
                assert all(r == responses[0] for r in responses)
                body = responses[0]
                items = body["items"]
                for item in items:
                    src = item["source"]
                    detail = api.get(
                        "/v1/products/" + item["product_id"],
                        params={
                            "source_dataset": src["dataset"],
                            "source_record_id": src["record_id"],
                        },
                    ).json()
                    assert detail["catalog_id"] == body["catalog_id"]
                    assert detail["item"] == {**item, "score": None}
                raw = expression(terms(parse(q).query))
                baseline = db.execute(
                    """select parent,d.title from words join docs d on words.rowid=d.id
                where words MATCH ? order by bm25(words,6,1),d.id limit 10""",
                    (raw,),
                ).fetchall()
                results[q] = dict(
                    matches=body["total_matches"],
                    bm25=[i for i, _ in baseline],
                    final=[p["product_id"] for p in items],
                    first=items[0]["title"] if items else None,
                )
            health = api.get("/healthz").json()
            # Verify click attribution and personalized recommendations through HTTP.
            first = results["吉他"]["final"][0]
            event = dict(
                user_id="visitor",
                event_id="one",
                request_id="page",
                position=1,
                kind="favorite",
                product_id=first,
            )
            assert api.post("/v1/events", json=event).json()["recorded"]
            rec = api.get("/v1/recommendations?user_id=visitor").json()
            assert rec["items"] and all(p["product_id"] != first for p in rec["items"])
            return dict(
                catalog_id=body["catalog_id"],
                records=health["record_count"],
                edges=db.execute("select count(*) from neighbors").fetchone()[0],
                detail_checks=sum(len(x["final"]) for x in results.values()),
                queries=results,
                first_ms=np.percentile(cold, [50, 95]).tolist(),
                repeat_ms=np.percentile(warm, [50, 95]).tolist(),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    report = measure(args.index)
    print(report["records"], report["first_ms"], report["repeat_ms"])
    (args.index.parent / "catalog-live.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
