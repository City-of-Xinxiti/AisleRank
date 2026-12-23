"""Estimate smoothed per-channel yield on development labels, score held-out queries."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from aislerank.config import Settings
from aislerank.evaluation.funnel import capture
from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k
from aislerank.schemas.catalog import SearchRequest
from aislerank.services.products import ProductService


def evaluate(cfg, labels, output):
    if cfg.engine != "hybrid":
        raise ValueError("Select the hybrid engine")
    cfg = cfg.model_copy(
        update={"graph_enabled": True, "candidate_policy": "rrf", "redis_url": None}
    )
    service = ProductService(cfg)
    service._ensure_loaded()
    output.mkdir(parents=True, exist_ok=True)
    service._retriever.graph.export(output / "edges.jsonl")
    weights = Counter()
    totals = Counter()
    unique = Counter()
    seen = set()
    for row in labels:
        if row["query"] in seen:
            raise ValueError("Repeated query")
        seen.add(row["query"])
        if row["split"] != "dev":
            continue
        with capture() as trace:
            service._search(SearchRequest(query=row["query"]))
        pools = {
            s["stage"]: {x["product"] for x in s["items"][: cfg.candidate_budget]}
            for s in trace["stages"]
            if s["stage"] in {"bm25", "tfidf", "tower", "vector", "graph"}
        }
        relevant = {k for k, v in row["grades"].items() if v >= 2}
        for name, items in pools.items():
            totals[name] += len(items)
            weights[name] += len(items & relevant)
            unique[name] += len(
                (items & relevant) - set().union(*(v for k, v in pools.items() if k != name))
            )
    learned = {k: (weights[k] + 1) / (v + 2) for k, v in totals.items()}
    test = [r for r in labels if r["split"] == "holdout"]
    if not test or not learned:
        raise ValueError("Provide dev and holdout queries")
    report = dict(
        catalog=service._catalog_id,
        weights=learned,
        dev_unique=unique,
        queries=len(test),
        budget=cfg.candidate_budget,
    )
    graph = service._retriever.graph
    for policy in ("lexical", "rrf", "equal", "rules", "learned"):
        service._retriever.graph = None if policy == "lexical" else graph
        parts = []
        mixed = []
        service._retriever.settings = cfg.model_copy(
            update={
                "candidate_policy": "rrf" if policy == "lexical" else policy,
                "channel_weights": learned,
            }
        )
        metrics = []
        for r in test:
            start = perf_counter()
            result = service._search(SearchRequest(query=r["query"], top_k=50))
            ids = [p.product_id for p in result.items]
            if result.has_more:
                ids.extend(
                    p.product_id
                    for p in service._search(
                        SearchRequest(query=r["query"], top_k=50, page=2)
                    ).items
                )
            elapsed = 1000 * (perf_counter() - start)
            relevant = {k for k, v in r["grades"].items() if v >= 2}
            if r.get("part"):
                parts.append(recall_at_k(ids, relevant, 10))
            if r.get("accessories"):
                mixed.extend(i in r["accessories"] for i in ids[:10])
            metrics.append([recall_at_k(ids, relevant, 100), ndcg_at_k(ids, r["grades"]), elapsed])
        report[policy] = dict(
            part_recall10=mean(parts) if parts else None,
            accessory_intrusion=mean(mixed) if mixed else None,
            recall100=mean(m[0] for m in metrics),
            ndcg10=mean(m[1] for m in metrics),
            p95_ms=float(np.percentile([m[2] for m in metrics], 95)),
        )
    (output / "comparison.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(evaluate(Settings(), json.loads(args.labels.read_text()), args.output))
