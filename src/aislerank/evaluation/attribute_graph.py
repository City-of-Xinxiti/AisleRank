"""Inductive attribute aggregation and time-split cold item evaluation."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from torch.nn import functional as F

from aislerank.evaluation.collaborative import bpr
from aislerank.evaluation.recommend import score, split
from aislerank.recommendation.policy import identity
from aislerank.retrieval.relations import classify


def attributes(products):
    texts = []
    for p in products:
        brand = classify(p.title.casefold()).brand or p.title.split()[0]
        texts.append(
            f"{p.title} brand_{brand} category_{p.source.dataset} price_{int(math.log2(1 + (p.price or 0)))}"
        )
    return HashingVectorizer(n_features=512, dtype=np.float32).transform(texts).toarray()


def aggregate(a, features, mode):
    graph = normalize(a, norm="l1")
    if mode == "pin":
        graph = graph + graph @ graph
    graph.setdiag(0)
    graph.eliminate_zeros()
    for i in range(graph.shape[0]):
        row = graph.data[graph.indptr[i] : graph.indptr[i + 1]]
        if len(row) > 12:
            row[np.argsort(row)[:-12]] = 0
    graph.eliminate_zeros()
    if mode == "sage":
        graph.data.fill(1)
    neighbors = normalize(graph, norm="l1") @ features
    x = torch.tensor(np.hstack([features, neighbors]), dtype=torch.float)
    torch.manual_seed(42)
    layer = torch.nn.Linear(x.shape[1], 64, bias=False)
    opt = torch.optim.Adam(layer.parameters(), lr=0.005)
    src, dst = a.nonzero()
    for _ in range(10):
        z = F.normalize(layer(x), dim=1)
        neg = torch.randint(len(x), (len(src),))
        loss = F.softplus(-5 * (z[src] * (z[dst] - z[neg])).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return F.normalize(layer(x), dim=1).detach().numpy()


def run(root, folder):
    torch.set_num_threads(3)
    catalog, _, histories, targets, cut = split(root)
    items = {p.product_id: p for p in catalog}
    keys = list(items)
    ids = {k: i for i, k in enumerate(keys)}
    users = {u: i for i, u in enumerate(histories)}
    rows, cols = zip(*[(users[u], ids[k]) for u, h in histories.items() for k in h], strict=True)
    x = sparse.csr_matrix(
        (np.ones(len(rows), np.float32), (rows, cols)), shape=(len(users), len(keys))
    )
    counts = x.sum(0).A1
    test = [users[u] for u in targets]
    features = attributes(items.values())
    adj = x.T @ x
    adj.setdiag(0)
    adj.eliminate_zeros()
    report = {}

    def evaluate(name, scores):
        preds = {}
        for u, row in zip(targets, scores, strict=True):
            row[x[users[u]].indices] = -np.inf
            preds[u] = [keys[j] for j in np.argsort(-row, kind="stable")[:10]]
        report[name] = {}
        for group, mask in [
            ("all", counts >= 0),
            ("new", counts == 0),
            ("tail", (counts > 0) & (counts <= 5)),
        ]:
            subset = {u: t for u, t in preds.items() if mask[ids[targets[u]]]}
            report[name][group] = score(subset, targets) if subset else {"users": 0}

    cf = normalize(x.T)
    evaluate("itemcf", (x[test] @ cf @ cf.T).toarray())
    u, v = bpr(x, 2)
    evaluate("lightgcn", u[test] @ v.T)
    folder.mkdir(exist_ok=True, parents=True)
    for mode in ("sage", "pin"):
        z = aggregate(adj, features, mode)
        evaluate(mode, (x[test] @ z) @ z.T)
        neighbors = {}
        for j in range(0, len(keys), 128):
            for i, row in enumerate(z[j : j + 128] @ z.T, j):
                row[i] = -np.inf
                neighbors[keys[i]] = [keys[k] for k in np.argsort(-row)[: min(40, len(keys) - 1)]]
        (folder / f"{mode}.json").write_text(
            json.dumps(dict(catalog=identity(catalog), cutoff=cut, neighbors=neighbors, kind=mode))
        )
    (folder / "graph.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/processed/search_sample"))
    p.add_argument("--folder", type=Path, default=Path("data/processed/stage6"))
    run(**vars(p.parse_args()))
