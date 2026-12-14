"""Time-based next distinct parent benchmark, common catalog for all models."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from aislerank.data.catalog import load_catalog
from aislerank.evaluation.metrics import ndcg_at_k
from aislerank.recommendation.recommender import Recommender, interactions


def split(root):
    catalog = [p for f in sorted(root.glob("meta_*.jsonl")) for p in load_catalog(f)]
    events = sorted(interactions(root / "events.jsonl"), key=lambda e: e["timestamp"])
    cutoff = events[int(len(events) * 0.8)]["timestamp"]
    train = [e for e in events if e["timestamp"] < cutoff]
    histories = defaultdict(list)
    targets = {}
    for e in events:
        u, i = e["user_id"], e["product_id"]
        if e["timestamp"] < cutoff:
            if i not in histories[u]:
                histories[u].append(i)
        elif u in histories and i not in histories[u]:
            targets.setdefault(u, i)
    return catalog, train, histories, targets, cutoff


def score(predictions, targets):
    gains = [ndcg_at_k(ids, {targets[u]: 1}) for u, ids in predictions.items()]
    return dict(
        users=len(gains), hit10=float(np.mean(np.array(gains) > 0)), ndcg10=float(np.mean(gains))
    )


if __name__ == "__main__":
    catalog, train, histories, targets, cutoff = split(Path("data/processed/search_sample"))
    model = Recommender(catalog, train)
    print("test users", len(targets))
    results = dict(cutoff=cutoff, train_events=len(train), items=len(model.ids))
    for mode in ("popular", "itemcf", "content", "hybrid"):
        predictions = {u: model.recommend(u, mode=mode) for u in targets}
        results[mode] = score(predictions, targets)
        for source in sorted({p.source.dataset for p in catalog}):
            subset = {
                u: ids
                for u, ids in predictions.items()
                if model.catalog[targets[u]].source.dataset == source
            }
            if subset:
                results[mode][source] = score(subset, targets)
    print(json.dumps(results, indent=2))
    Path("data/processed/search_sample/recommend.json").write_text(json.dumps(results, indent=2))
