"""Local event replay, drift alerts, experiment arbitration and rollback drill."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from scipy.stats import chisquare

from aislerank.config import Settings
from aislerank.data.windows import Windows
from aislerank.evaluation.snapshot import OUT
from aislerank.main import create_app
from aislerank.services.releases import assignment, publish, rollback


def replay(rng):
    rows = [
        dict(
            event_id=str(i),
            user_id=str(i % 200),
            ts=i,
            received=i + int(delay),
            kind="click" if i % 7 == 0 else "impression",
        )
        for i, delay in enumerate(rng.integers(0, 1200, 18000))
    ]
    frame = pd.DataFrame(sorted(rows + rows[:1000], key=lambda row: row["received"]))
    windows = Windows()
    for event in frame.to_dict("records"):
        windows.add(event)
    baseline = duckdb.sql("""with first_event as (select * from frame qualify row_number() over(partition by event_id order by received)=1)
    select user_id,ts//3600*3600 as t,kind,count(*) from first_event where received<ts//3600*3600+4200 group by all""").fetchall()
    assert windows.snapshot(20000) == {(u, t, k): n for u, t, k, n in baseline}
    frame.to_parquet(OUT / "replay.parquet")
    return dict(
        events=len(frame),
        windows=len(baseline),
        differences=0,
        p95_lag_seconds=float(np.percentile(frame.received - frame.ts, 95)),
        **windows.rejected,
    )


def drift(reference, current):
    edges = np.quantile(reference, np.arange(0.1, 1, 0.1))

    def histogram(x):
        p = np.bincount(np.searchsorted(edges, x[np.isfinite(x)]), minlength=10) + 0.5
        return p / p.sum()

    p, q = histogram(reference), histogram(current)
    return float(((q - p) * np.log(q / p)).sum()) > 0.2 or bool(np.isnan(current).mean() > 0.05)


def exercise():
    cfg = Settings(
        _env_file=None,
        catalog_paths=sorted(Path("data/processed/search_sample").glob("meta_*.jsonl")),
        metrics_enabled=True,
        log_level="ERROR",
    )
    with TestClient(create_app(cfg)) as c:

        def search(word):
            start = time.perf_counter()
            res = c.get("/v1/products/search", params={"q": word})
            return (
                res.status_code,
                (time.perf_counter() - start) * 1000,
                [p["product_id"] for p in res.json()["items"]],
            )

        base = search("吉他")

        class Failed:
            def search(self, q):
                raise TimeoutError()

        engine = c.app.state.service._retriever
        engine.multilingual = Failed()
        assert base[2] and search("吉他")[2] == base[2]
        engine.multilingual = None
        results = {"timeout_fallback": True}
        for threads in [1, 4, 8]:
            start = time.perf_counter()
            with ThreadPoolExecutor(threads) as executor:
                rows = list(
                    executor.map(search, ["吉他", "洗面奶", "coffee maker", "microphone"] * 20)
                )
            results[str(threads)] = dict(
                qps=len(rows) / (time.perf_counter() - start),
                p95_ms=float(np.percentile([r[1] for r in rows], 95)),
                errors=sum(r[0] != 200 for r in rows),
            )
        assert "rank_search_results_count" in c.get("/metrics").text
        return results


def run():
    rng = np.random.default_rng(42)
    result = {"simulation": True, "events": replay(rng)}
    allocations = {"itemcf": 25, "multi_interest": 25}
    users = list(map(str, range(10000)))
    groups = [assignment(u, "rank", allocations) for u in users]
    assert groups == [assignment(u, "rank", allocations) for u in users]
    counts = [groups.count(g) for g in [*allocations, "hybrid"]]
    result["split"] = dict(counts=counts, srm_p=chisquare(counts, [2500, 2500, 5000]).pvalue)
    reference = rng.normal(size=5000)
    result["drift"] = {
        str(delta): sum(drift(reference, rng.normal(delta, 1, 1000)) for _ in range(100))
        for delta in [0, 1]
    }
    with TemporaryDirectory() as folder:
        root = Path(folder)
        model = OUT / "click/1/model.onnx"
        assert publish(root, "v1", model, "catalog1", True, 1, 0.9)
        assert not publish(root, "bad", model, "catalog2", True, 0.5, 0.9)
        assert not publish(root, "pending", model, "catalog2", False, 1, 0.9)
        assert publish(root, "v2", model, "catalog2", True, 1, 0.9)
        start = time.perf_counter()
        assert rollback(root)["release"] == "v1"
        result["pointer_restore_ms"] = (time.perf_counter() - start) * 1000
    result["local"] = exercise()
    # FP32 parameter, gradient and two optimizer moments per row.
    result["sharding"] = {
        str(cards): dict(
            bytes_per_rank=100_000_000 * 128 * 4 * 4 // cards,
            expected_remote_vector_bytes_per_batch=4096 * 20 * 128 * 4 * (1 - 1 / cards),
        )
        for cards in [1, 2, 4, 8]
    }
    print(result)
    (OUT / "platform.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
