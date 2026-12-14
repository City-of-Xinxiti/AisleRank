"""Train retrieval and reranking on the same ESCI splits."""

import json
import time

import duckdb
import faiss
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from aislerank.evaluation.metrics import ndcg_at_k
from aislerank.evaluation.search import OUT
from aislerank.ranking.encoders import CrossEncoder, Towers, encode


def benchmark():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(2)
    frame = pd.read_parquet(OUT / "features.parquet")
    titles = dict(
        duckdb.sql(
            "select product_id,product_title from 'data/raw/esci/products.parquet' where product_locale='us' and product_id in (select item from frame)"
        ).fetchall()
    )
    q = torch.tensor([encode(s, 8) for s in frame.q])
    d = torch.tensor([encode(titles[i], 20) for i in frame["item"]])
    y = torch.tensor((frame.y == 3).to_numpy(), dtype=torch.float)
    train = torch.tensor(frame.index[frame.part == "train"].to_numpy())
    test = torch.tensor(frame.index[frame.part == "test"].to_numpy())
    pos = train[y[train] == 1]
    towers = Towers()
    opt = torch.optim.AdamW(towers.parameters(), lr=0.003)
    for _ in range(3):
        for b in pos[torch.randperm(len(pos))].split(128):
            z = towers(q[b], d[b])
            same = (q[b, None] == q[None, b]).all(-1)
            loss = F.cross_entropy(
                z.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool), -1e6),
                torch.arange(len(b)),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(towers.state_dict(), OUT / "towers.pt")
    cross = CrossEncoder()
    opt = torch.optim.AdamW(cross.parameters(), lr=0.002)
    for b in train[torch.randperm(len(train))].split(128):
        loss = F.binary_cross_entropy_with_logits(cross(q[b], d[b]), y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(cross.state_dict(), OUT / "cross.pt")
    cross.eval()
    report = {}
    with torch.no_grad():
        subset = frame.iloc[test.numpy()].copy()
        subset["cross"] = torch.cat([cross(q[b], d[b]) for b in test.split(128)]).numpy()
        docs = towers.encode(d[test], towers.item).numpy()
        queries = towers.encode(q[test], towers.query).numpy()
        subset["dual"] = (queries * docs).sum(1)
        for name in ["cross", "dual"]:
            gains = []
            for _, g in subset.groupby("q"):
                gains.append(
                    ndcg_at_k(
                        g.sort_values(name, ascending=False)["item"].tolist(),
                        dict(zip(g["item"], g.y, strict=True)),
                    )
                )
            report[name] = float(np.mean(gains))
        docs = docs[~subset["item"].duplicated()]
        queries = queries[~subset.q.duplicated()]
        exact = faiss.IndexFlatIP(64)
        ann = faiss.IndexHNSWFlat(64, 24, faiss.METRIC_INNER_PRODUCT)
        ann.hnsw.efSearch = 64
        for name, index in [("exact", exact), ("hnsw", ann)]:
            index.add(docs)
            start = time.perf_counter()
            _, ids = index.search(queries, 10)
            report[name + "_ms_batch"] = (time.perf_counter() - start) * 1000
            report[name + "_bytes"] = int(faiss.serialize_index(index).size)
            if name == "exact":
                reference = ids
            else:
                report["ann_overlap10"] = float(
                    np.mean(
                        [len(set(a) & set(b)) / 10 for a, b in zip(ids, reference, strict=True)]
                    )
                )
    print(report)
    (OUT / "neural.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    benchmark()
