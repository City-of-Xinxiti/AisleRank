"""Replay disjoint first requests, mixed traffic, and hot pages via the gateway."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from aislerank.evaluation.catalog_live import QUERIES

ROOT = Path("data/processed/v4")


def run(url, levels=(10, 1, 30), *, separate_sessions=False):
    queries = [
        json.loads(line)["q"]
        for line in (ROOT / "comparison/runs.jsonl").read_text(encoding="utf8").splitlines()
    ]
    rng = np.random.default_rng(42)
    remaining = [q for q in queries if q not in QUERIES]
    rng.shuffle(remaining)
    report = {}
    with httpx.Client(
        timeout=30, trust_env=False, limits=httpx.Limits(max_keepalive_connections=32)
    ) as api:

        def get(q):
            start = perf_counter()
            response = api.get(url, params={"q": q, "user_id": "load-user"})
            response.raise_for_status()
            data = response.json()
            return (
                (perf_counter() - start) * 1000,
                data.get("strategy", "").endswith(".fallback"),
                data["strategy"],
            )

        for j, n in enumerate(levels):
            cold = remaining[j * 160 : (j + 1) * 160]
            stats = {}
            with ThreadPoolExecutor(n) as executor:
                for mode, qs in [
                    ("first", cold[:100]),
                    ("mixed", [v for i, q in enumerate(cold[100:]) for v in (QUERIES[i % 15], q)]),
                    ("warm", list(QUERIES) * 10),
                    ("repeat", [QUERIES[0]] * 150),
                ]:
                    if separate_sessions:
                        api.cookies.clear()
                    if mode == "warm":
                        for q in QUERIES:
                            get(q)
                    start = perf_counter()
                    rows = list(executor.map(get, qs))
                    elapsed = perf_counter() - start
                    times = [t for t, _, _ in rows]
                    stats[mode] = dict(
                        count=len(rows),
                        p50_ms=float(np.median(times)),
                        p95_ms=float(np.percentile(times, 95)),
                        qps=len(rows) / elapsed,
                        fallbacks=sum(f for _, f, _ in rows),
                        strategies=sorted({s for _, _, s in rows}),
                    )
            report[str(n)] = stats
            print(
                n,
                [(k, round(v["p95_ms"], 1), v["fallbacks"]) for k, v in stats.items()],
                flush=True,
            )
    return report


if __name__ == "__main__":
    result = run("http://127.0.0.1:8090/api/rank/v1/products/search")
    (ROOT / "load-matrix.json").write_text(json.dumps(result, indent=2))
