"""Chronological candidate generation shared between training and serving."""

from collections import Counter
from math import log1p


def candidates(history, edges, similar, popular):
    seen = set(history)
    graph = Counter()
    content = Counter()
    rank = Counter()
    for j, seed in enumerate(history[:6]):
        for i, (item, w) in enumerate(sorted(edges(seed), key=lambda pair: (-pair[1], pair[0]))):
            graph[item] += w / (1 + j)
            rank[item] += 1 / (1 + i) / (1 + j)
        for i, item in enumerate(similar(seed)):
            content[item] += 1 / (1 + i) / (1 + j)
    pool = set(graph) | set(content)
    for i, item in enumerate(popular):
        if i >= 100 + len(seen):
            break
        pool.add(item)
    keys = sorted(pool - seen)
    x = [
        [
            graph[k],
            rank[k],
            content[k],
            log1p(popular.get(k, 0)),
            int(k in graph and k in content),
            len(history[:20]),
            len(graph),
            int(bool(graph)),
        ]
        for k in keys
    ]
    return keys, x, graph


def recommend(model, history, edges, similar, popular, limit):
    keys, x, _ = candidates(history, edges, similar, popular)
    if not keys:
        return []
    import numpy as np

    pred = model.predict(np.asarray(x), num_threads=1)
    return [keys[i] for i in (-pred).argsort(kind="stable")[:limit]]
