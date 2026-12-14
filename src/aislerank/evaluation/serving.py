"""Measure warmed local search through the ASGI app with fixed concurrency."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.main import create_app


def run():
    root = Path("data/processed/search_sample")
    cfg = Settings(
        _env_file=None,
        catalog_paths=sorted(root.glob("meta_*.jsonl")),
        metrics_enabled=True,
        log_level="ERROR",
    )
    with TestClient(create_app(cfg)) as client:

        def request(query):
            start = perf_counter()
            result = client.get("/v1/products/search", params={"q": query})
            result.raise_for_status()
            return (perf_counter() - start) * 1000, len(result.json()["items"])

        queries = [
            "吉他",
            "咖啡机",
            "microphone",
            "guitar strings",
            "black wig",
            "filter",
            "洗面奶",
        ]
        for q in queries:
            request(q)
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=4) as executor:
            rows = list(executor.map(request, queries * 20))
        elapsed = perf_counter() - start
        assert "rank_request_seconds_count" in client.get("/metrics").text
        times = [r[0] for r in rows]
        result = dict(
            engine=cfg.engine,
            records=client.get("/healthz").json()["record_count"],
            threads=4,
            requests=len(times),
            queries=queries,
            qps=len(times) / elapsed,
            p50_ms=np.median(times),
            p95_ms=np.percentile(times, 95),
        )
        Path("data/processed/serving.json").write_text(json.dumps(result, indent=2))
        print(result)


if __name__ == "__main__":
    run()
