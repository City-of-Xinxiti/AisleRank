"""Replay 10 concurrent clients through the Go gateway and a local Rank candidate."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from aislerank.evaluation.catalog_live import QUERIES


def run(url):
    with httpx.Client(timeout=30, trust_env=False) as api, ThreadPoolExecutor(10) as executor:

        def get(q):
            start = perf_counter()
            res = api.get(url, params={"q": q, "user_id": "http-replay"})
            res.raise_for_status()
            if not res.headers.get("x-gateway-request-id"):
                raise ValueError("Gateway trace missing")
            return (perf_counter() - start) * 1000, res.json()

        warm = [get(q)[1] for q in QUERIES]
        report = dict(strategy=warm[0]["strategy"], concurrency=10, queries=len(QUERIES))
        for name, queries in [("warm", list(QUERIES) * 10), ("repeat", [QUERIES[0]] * 150)]:
            start = perf_counter()
            rows = list(executor.map(get, queries))
            elapsed = perf_counter() - start
            for q, (_, res) in zip(queries, rows, strict=True):
                if res != warm[QUERIES.index(q)]:
                    raise ValueError("Unstable response")
            times = [t for t, _ in rows]
            report[name] = dict(
                requests=len(times),
                qps=len(times) / elapsed,
                p95_ms=float(np.percentile(times, 95)),
            )
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8090/api/rank/v1/products/search")
    parser.add_argument("--output", type=Path, default=Path("data/processed/v4/http-replay.json"))
    args = parser.parse_args()
    result = run(args.url)
    print(result)
    args.output.write_text(json.dumps(result, indent=2))
