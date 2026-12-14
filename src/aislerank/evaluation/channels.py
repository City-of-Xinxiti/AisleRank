"""Measure marginal retrieval and reranking on the selected ESCI catalog."""

import json
from collections import defaultdict
from time import perf_counter

import duckdb
import faiss
import numpy as np
import pandas as pd
import torch

from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k
from aislerank.evaluation.search import OUT
from aislerank.ranking.inference import Neural
from aislerank.retrieval.hybrid import Hybrid, fuse
from aislerank.schemas.catalog import Product


def ids(rows):
    return [c.product_id for c in rows]


def run():
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(1)
    frame = pd.read_parquet(OUT / "features.parquet")
    rows = duckdb.sql("""
        SELECT product_id,product_title FROM 'data/raw/esci/products.parquet'
        WHERE product_locale='us' AND product_id IN (SELECT item FROM frame)
        ORDER BY product_id
    """).fetchall()
    products = [
        Product(product_id=i, title=t, source=dict(dataset="esci:us", record_id=i)) for i, t in rows
    ]
    engine = Hybrid()
    engine.fit(products)
    neural = Neural(OUT, products)
    scores = defaultdict(list)
    elapsed = defaultdict(list)
    extra = lost = gained = 0
    dev = frame[frame.part == "dev"]
    for query, group in dev.groupby("q"):
        grades = dict(zip(group["item"], group.y, strict=True))
        exact = {i for i, v in grades.items() if v == 3}
        channels = [e.search(query, None) for e in engine.channels]
        dual = neural.search(query)
        lexical = fuse(channels)[:100]
        mixed = fuse([*channels, dual])[:100]
        baseline = set(ids(lexical)) & exact
        combined = set(ids(mixed)) & exact
        extra += len((set(ids(dual)) & exact) - baseline)
        lost += len(baseline - combined)
        gained += len(combined - baseline)
        for name, result in [("lexical", lexical), ("dual", dual), ("mixed", mixed)]:
            scores[name + "_recall100"].append(recall_at_k(ids(result), exact, 100))
            scores[name + "_ndcg10"].append(ndcg_at_k(ids(result), grades))
        for budget in (10, 20, 50, 100):
            start = perf_counter()
            ranked = neural.rerank(query, mixed[:budget]) if mixed else []
            elapsed[str(budget)].append((perf_counter() - start) * 1000)
            scores[f"cross_{budget}_ndcg10"].append(ndcg_at_k(ids(ranked), grades))
    report = dict(
        products=len(products),
        queries=dev.q.nunique(),
        dual_extra=extra,
        mixed_lost=lost,
        mixed_gained=gained,
        mean={k: float(np.mean(v)) for k, v in scores.items()},
        cross_p95_ms={k: float(np.percentile(v, 95)) for k, v in elapsed.items()},
    )
    print(report)
    (OUT / "channels.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
