"""MMR with normalized rank relevance and title Jaccard similarity."""

import re

from aislerank.evaluation.funnel import stage


def diversify(items, limit, strength, mode):
    pool = {p.product_id: p for p in items}
    stage("recommend_pool", pool, mode=mode)
    words = {k: set(re.findall(r"\w+", p.title.casefold())) for k, p in pool.items()}
    penalty = dict.fromkeys(pool, 0.0)
    relevance = {k: 1 / (1 + i / 10) for i, k in enumerate(pool)}
    chosen = []
    while pool and len(chosen) < limit:
        best = max(pool, key=lambda k: (1 - strength) * relevance[k] - strength * penalty[k])
        chosen.append(pool.pop(best))
        for k in pool:
            penalty[k] = max(
                penalty[k], len(words[k] & words[best]) / max(1, len(words[k] | words[best]))
            )
    stage("mmr", [p.product_id for p in chosen])
    return chosen
