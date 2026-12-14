"""Run a separate synthetic traffic replay against local Rank services."""

import json
import os
import random
import subprocess
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import mean
from uuid import uuid4

import httpx
import numpy as np
import onnxruntime as ort
import psycopg
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.data.export import export
from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k
from aislerank.main import create_app
from aislerank.ranking.feedback import train

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STATE = ROOT / ".tools/rank-local"
V4 = ROOT / "data/processed/v4"
BROKER = "127.0.0.1:9092"
DATA = json.loads((HERE / "synthetic.json").read_text(encoding="utf8"))


def check_services(http):
    with TestClient(
        create_app(
            Settings(
                _env_file=None,
                engine="elastic",
                elastic_url="http://127.0.0.1:19200",
                log_level="ERROR",
                catalog_paths=sorted((ROOT / "data/processed/search_sample").glob("meta_*.jsonl")),
            )
        )
    ) as api:
        hits = api.get("/v1/products/search", params={"q": "guitar"}).raise_for_status().json()
        assert hits["items"]
    jobs = http.get("http://127.0.0.1:8081/jobs/overview").raise_for_status().json()["jobs"]
    assert any(j["state"] == "RUNNING" and j["name"].endswith(".hourly") for j in jobs)
    x = np.arange(8 * 39, dtype=np.int64).reshape(8, 39)
    session = ort.InferenceSession(
        str(V4 / "click/1/model.onnx"), providers=["CPUExecutionProvider"]
    )
    expected = session.run(None, {"fields": x})[0].ravel()
    response = (
        http.post(
            "http://127.0.0.1:8100/v2/models/click/infer",
            json={
                "inputs": [
                    dict(
                        name="fields",
                        datatype="INT64",
                        shape=list(x.shape),
                        data=x.ravel().tolist(),
                    )
                ]
            },
        )
        .raise_for_status()
        .json()
    )
    actual = np.asarray(response["outputs"][0]["data"])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    return dict(
        elastic_matches=hits["total_matches"],
        triton_batch=len(actual),
        max_abs_error=float(np.abs(actual - expected).max()),
    )


def simulate(api, run, folder):
    rng = random.Random(42)
    items = {}
    grades = {}
    for q, values in DATA["grades"].items():
        grades[q] = {p: int(g) for g, ids in values.items() for p in ids.split()}
        result = api.get("/v1/products/search", params={"q": q}).raise_for_status().json()
        assert result["catalog_id"] == DATA["catalog"]
        items[q] = result
    now = int(time.time())
    for i in range(60):
        q = list(items)[i % len(items)]
        result = items[q]
        cards = result["items"]
        weights = [
            (2 ** grades[q][p["product_id"]] - 1) / (j + 1) ** 0.3 for j, p in enumerate(cards)
        ]
        choice = rng.choices(range(len(cards)), weights=weights)[0]
        actions = [(j, "impression") for j in range(len(cards))] + [(choice, "click")]
        if i % 3 == 0:
            actions.append((choice, "favorite"))
        if i % 5 == 0:
            actions.append((choice, "cart"))
        if i % 15 == 0:
            actions.append((choice, "purchase"))
        for n, (j, kind) in enumerate(actions):
            card = cards[j]
            event = dict(
                event_id=f"{run}-{i}-{n}",
                user_id=f"{run}-{i % 12}",
                request_id=f"{run}-{i}",
                product_id=card["product_id"],
                position=j + 1,
                kind=kind,
                event_time=now - 65 + i + int(kind != "impression"),
                experiment="synthetic-" + result["strategy"],
                search_query=q,
                source_dataset=card["source"]["dataset"],
                source_record_id=card["source"]["record_id"],
                catalog_id=result["catalog_id"],
            )
            assert api.post("/v1/events", json=event).raise_for_status().json()["recorded"]
    assert not api.post("/v1/events", json=event).raise_for_status().json()["recorded"]
    with closing(api.app.state.service.feedback.connect()) as db:
        training = train(db, DATA["catalog"], folder / "candidate.json", now + 1801)
        expected = db.execute(
            "select user,ts-ts%3600,kind,count(*) from events group by 1,2,3"
        ).fetchall()
    (folder / "expected.json").write_text(json.dumps(expected))
    print("synthetic", run, training["requests"], "training requests", flush=True)
    return expected, training, grades, items


def check_pipeline(http, run, folder, expected):
    os.environ.update(
        RANK_FEEDBACK_DB=str(folder / "events.db"),
        KAFKA_BOOTSTRAP_SERVERS=BROKER,
        RANK_POSTGRES_DSN="postgresql://rank:"
        + (STATE / "pg.secret").read_text().strip()
        + "@127.0.0.1:15432/postgres",
    )
    export()
    export()
    with psycopg.connect(os.environ["RANK_POSTGRES_DSN"]) as db:
        actual = db.execute(
            "select user_id,ts-mod(ts,3600),kind,count(*) from rank_events "
            "where sent and user_id like %s group by 1,2,3",
            (run + "-%",),
        ).fetchall()
    assert sorted(actual) == sorted(expected)
    subprocess.run(
        [STATE / "feast-env/Scripts/python.exe", HERE / "materialize.py", run],
        env=dict(os.environ, FEAST_USAGE="False", PYTHONUTF8="1"),
        check=True,
        timeout=90,
    )
    users = sorted({u for u, *_ in expected})
    latest = {u: max(b for a, b, _, _ in expected if a == u) for u in users}
    counts = Counter({(u, k): n for u, b, k, n in expected if b == latest[u]})
    deadline = time.monotonic() + 30
    while True:
        response = (
            http.post(
                "http://127.0.0.1:6566/get-online-features",
                json={
                    "features": ["rank_hourly:clicks", "rank_hourly:impressions"],
                    "entities": {"user_id": users},
                },
            )
            .raise_for_status()
            .json()
        )
        columns = dict(zip(response["metadata"]["feature_names"], response["results"], strict=True))
        if all(
            list(map(int, columns[kind + "s"]["values"])) == [counts[u, kind] for u in users]
            for kind in ("click", "impression")
        ):
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Feast hourly totals")
        time.sleep(0.5)
    return dict(
        events=sum(n for *_, n in expected), hourly_keys=len(expected), feast_users=len(users)
    )


def compare(cfg, grades, items):
    settings = cfg.model_copy(
        update=dict(
            vector_root=ROOT / "data/processed/vectors",
            encoder_root=ROOT / "data/raw",
            tower_path=ROOT / "data/processed/esci/towers.pt",
            semantic_timeout_ms=10000,
        )
    )
    scores = {}
    with TestClient(create_app(settings)) as candidate:
        for q, labels in grades.items():
            other = candidate.get("/v1/products/search", params={"q": q}).raise_for_status().json()
            assert not other["strategy"].endswith(".fallback")
            lists = [[p["product_id"] for p in r["items"]] for r in (items[q], other)]
            assert set(labels) >= set(lists[0] + lists[1]), q
            relevant = {p for p, g in labels.items() if g >= 2}
            scores[q] = {
                name: [ndcg_at_k(ids, labels), recall_at_k(ids, relevant)]
                for name, ids in zip(("lexical", "vectors"), lists, strict=True)
            }
    return dict(
        labels=sum(map(len, grades.values())),
        source=DATA["source"],
        queries=scores,
        mean_ndcg10={k: mean(row[k][0] for row in scores.values()) for k in ("lexical", "vectors")},
        pooled_recall10={
            k: mean(row[k][1] for row in scores.values()) for k in ("lexical", "vectors")
        },
    )


def main():
    run = "sim-" + uuid4().hex[:12]
    folder = STATE / run
    folder.mkdir()
    cfg = Settings(
        _env_file=None,
        engine="indexed",
        index_path=V4 / "catalog-v2.db",
        feedback_db=folder / "events.db",
        log_level="ERROR",
    )
    with httpx.Client(trust_env=False, timeout=15) as http:
        report = check_services(http)
        with TestClient(create_app(cfg)) as api:
            expected, training, grades, items = simulate(api, run, folder)
        report.update(check_pipeline(http, run, folder, expected))
    report.update(run=run, training=training, search=compare(cfg, grades, items))
    (folder / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(folder, json.dumps({k: v for k, v in report.items() if k != "training"}))


if __name__ == "__main__":
    main()
