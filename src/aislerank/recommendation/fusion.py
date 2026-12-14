"""Rank fusion shared by the serving index and chronological replay."""

from collections import Counter
from itertools import chain, islice


def recommend(history, edges, similar, popular, limit):
    scores = Counter()
    seen = set(history)
    for position, seed in enumerate(history[:6]):
        decay = 1 / (position + 1)
        graph = sorted(edges(seed), key=lambda x: (-x[1], x[0]))
        for rank, (item, weight) in enumerate(graph):
            scores[item] += decay * (1 / (rank + 2) + weight)
        for rank, item in enumerate(similar(seed)):
            scores[item] += decay * (0.18 if graph else 0.8) / (rank + 2)
    ordered = sorted(scores, key=lambda i: (-scores[i], i))

    def candidates():
        for item in chain(ordered, popular):
            if item not in seen:
                seen.add(item)
                yield item

    return list(islice(candidates(), limit))
