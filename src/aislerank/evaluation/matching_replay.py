"""Measure full catalog matching on fixed queries and held-out title fragments."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from aislerank.config import Settings
from aislerank.evaluation.catalog_live import QUERIES
from aislerank.schemas.catalog import SearchRequest
from aislerank.services.products import ProductService


def run(index, root):
    torch.set_num_threads(2)
    service = ProductService(Settings(engine="indexed", index_path=index, matching_root=root))
    service._ensure_loaded()
    db = service._retriever
    with db.connect() as conn:
        rows = conn.execute("select id,title from docs where id>24000 and id%3943=1").fetchall()
    snapshot = root / f"{db.catalog_id}.json"
    artifacts = [snapshot, root / "weights.pt"]
    artifacts.extend(
        root / "blocks" / name for name, _ in json.loads(snapshot.read_text())["blocks"]
    )
    report = dict(
        catalog=db.catalog_id,
        documents=db.count,
        index_bytes=sum(p.stat().st_size for p in artifacts),
    )
    matched = {k: 0 for k in db.matching.modes}
    for key, title in rows:
        for name, hits in db.matching.search(" ".join(title.split()[:5])).items():
            matched[name] += key in list(hits)[:100]
    report.update(
        heldout=len(rows),
        title_recall100={k: v / len(rows) if rows else None for k, v in matched.items()},
    )
    times = []
    for q in QUERIES:
        start = time.perf_counter()
        service.search_products(SearchRequest(query=q))
        times.append(time.perf_counter() - start)
    report.update(
        queries=len(times),
        qps=len(times) / sum(times),
        p50_ms=float(np.median(times) * 1000),
        p95_ms=float(np.percentile(times, 95) * 1000),
    )
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
