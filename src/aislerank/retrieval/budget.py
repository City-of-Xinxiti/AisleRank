"""Record-level adjacency and weighted fair candidate allocation."""

import json
import re
from collections import defaultdict
from pathlib import Path

from aislerank.retrieval.relations import classify
from aislerank.schemas.retrieval import Candidate


class Graph:
    def __init__(self, products):
        self.products = products
        self.links = defaultdict(list)
        for i, p in enumerate(products):
            t = classify(p.title.casefold())
            for kind in ("family", "brand", "model", "accessory"):
                value = getattr(t, kind)
                if value:
                    self.links[kind, value].append((i, 1.0 if kind == "model" else 0.8, "title"))
            for field, text in [("title", p.title), *(("features", v) for v in p.features)]:
                for m in re.finditer(
                    r"\b(compatible with|fits|replacement for|replaces)\s+(?:[a-z]+\s+)?([a-z]{1,6}-?\d{2,6}[a-z0-9-]*)\b",
                    text,
                    re.I,
                ):
                    kind = "replacement" if m[1].lower().startswith("repl") else "fits"
                    self.links[kind, m[2].casefold()].append((i, 0.95, field))

    def export(self, path):
        with Path(path).open("w") as out:
            for (kind, key), edges in sorted(self.links.items()):
                for i, score, field in edges:
                    p = self.products[i]
                    out.write(
                        json.dumps(
                            dict(
                                kind=kind,
                                key=key,
                                product=p.product_id,
                                source=p.source.model_dump(mode="json"),
                                field=field,
                                confidence=score,
                            )
                        )
                        + "\n"
                    )

    def search(self, query):
        t = classify(query.casefold())
        scores = defaultdict(float)
        for kind in ("brand", "family", "model", "accessory", "replacement", "fits"):
            key = getattr(t, kind, t.model)
            if kind in ("replacement", "fits") and not (
                t.accessory or re.search("parts?|replacement|compatible", query, re.I)
            ):
                continue
            for i, weight, _ in self.links.get((kind, key), ()):
                scores[i] += weight
        return [
            Candidate(row_index=i, product_id=self.products[i].product_id, score=scores[i])
            for i in sorted(scores, key=lambda i: (-scores[i], i))
        ]


def allocate(channels, limit, mode, weights):
    queues = {k: iter(v) for k, v in channels.items() if v}
    used = defaultdict(int)
    selected = {}

    def weight(k):
        if mode == "learned":
            return max(0.01, float(weights[k]))
        if mode == "rules":
            sparse = len(channels["bm25"]) < limit // 3
            return 2 if (k in ("vector", "tower", "graph")) == sparse else 1
        return 1

    while queues and len(selected) < limit:
        k = min(queues, key=lambda name: (used[name] + 1) / weight(name))
        c = next(queues[k], None)
        if c is None:
            del queues[k]
        elif c.row_index not in selected:
            selected[c.row_index] = c
            used[k] += 1
    return set(selected)
