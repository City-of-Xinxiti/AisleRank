"""Compare graph, neighborhood and latent recommendation with the same cutoff."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import bmat, csr_matrix
from sklearn.preprocessing import normalize

from aislerank.evaluation.recommend import score, split


def implicit_als(matrix):
    def update(x, other):
        gram = other.T @ other + 0.1 * np.eye(other.shape[1])
        output = []
        for i in range(x.shape[0]):
            v = other[x.indices[x.indptr[i] : x.indptr[i + 1]]]
            output.append(np.linalg.solve(gram + 10 * v.T @ v, 11 * v.sum(0)))
        return np.array(output)

    items = np.random.default_rng(42).normal(0, 0.1, (matrix.shape[1], 16))
    for _ in range(4):
        users = update(matrix, items)
        items = update(matrix.T.tocsr(), users)
    return users, items


def bpr(x, layers):
    torch.manual_seed(42)
    u, i = x.nonzero()
    m, n = x.shape
    edges = bmat([[None, x], [x.T, None]], format="coo")
    deg = np.sqrt(np.maximum(1, edges.sum(1).A1))
    adj = torch.sparse_coo_tensor(
        torch.tensor(np.stack([edges.row, edges.col]), dtype=torch.long),
        torch.tensor(1 / (deg[edges.row] * deg[edges.col]), dtype=torch.float),
        edges.shape,
        check_invariants=True,
    )
    embed = torch.nn.Parameter(torch.randn(m + n, 16) * 0.05)

    def propagate():
        h = [embed]
        for _ in range(layers):
            h.append(torch.sparse.mm(adj, h[-1]))
        return torch.stack(h).mean(0)

    opt = torch.optim.Adam([embed], lr=0.03)
    for _ in range(20):
        z = propagate()
        neg = torch.randint(n, (len(i),))
        ok = np.asarray(x[u, neg.numpy().copy()]).flatten() == 0
        gap = (z[u] * (z[m + i] - z[m + neg])).sum(1)
        loss = torch.nn.functional.softplus(-gap[ok]).mean() + 0.001 * embed.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    z = propagate().detach().numpy()
    return z[:m], z[m:]


def run():
    torch.set_num_threads(4)
    catalog, _, histories, targets, _ = split(Path("data/processed/search_sample"))
    keys = sorted({p.product_id for p in catalog})
    ids = {i: j for j, i in enumerate(keys)}
    users = {u: j for j, u in enumerate(histories)}
    rows, cols = zip(*[(users[u], ids[i]) for u, h in histories.items() for i in h], strict=True)
    x = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(users), len(keys)))
    test = [users[u] for u in targets]
    report = {}

    def evaluate(name, scores):
        predictions = {}
        for u, row in zip(targets, scores, strict=True):
            row[[ids[i] for i in histories[u]]] = -np.inf
            predictions[u] = [keys[j] for j in np.argsort(-row, kind="stable")[:10]]
        report[name] = score(predictions, targets)

    normalized = normalize(x)
    evaluate("usercf", (normalized[test] @ normalized.T @ x).toarray())
    from itertools import combinations

    pairs = {}
    for u, h in histories.items():
        for pair in combinations(sorted(h), 2):
            pairs.setdefault(pair, []).append(u)
    swing = np.zeros((len(keys), len(keys)))
    for (a, b), people in pairs.items():
        weight = sum(
            1 / (1 + len(set(histories[u]) & set(histories[v]))) for u, v in combinations(people, 2)
        )
        swing[ids[a], ids[b]] = swing[ids[b], ids[a]] = weight
    evaluate("swing", x[test] @ swing)
    for name, fit in [
        ("als", implicit_als),
        ("mf_bpr", lambda x: bpr(x, 0)),
        ("lightgcn", lambda x: bpr(x, 2)),
    ]:
        user, item = fit(x)
        evaluate(name, user[test] @ item.T)
    print(report)
    Path("data/processed/collaborative.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
