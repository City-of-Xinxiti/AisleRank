"""Matched 300-slot retrieval budgets on the ESCI title pool."""

import json
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from aislerank.data.title_channels import towers
from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k
from aislerank.ranking.encoders import encode
from aislerank.retrieval.multilingual import Multilingual
from aislerank.retrieval.relations import classify

ROOT = Path("data/processed/v4")


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    frame = duckdb.sql(
        "select part,q,item,y from 'data/processed/esci/features.parquet' order by part,q,item"
    ).df()
    rows = duckdb.sql(
        """select product_id,product_title from 'data/raw/esci/products.parquet' where product_locale='us' and product_id in (select item from frame) order by product_id"""
    ).fetchall()
    keys = [k for k, _ in rows]
    pos = {k: i for i, k in enumerate(keys)}
    titles = [t for _, t in rows]
    with np.load(ROOT / "bge-small-en-v1.5.npz") as cache:
        if keys != cache["keys"].tolist():
            raise ValueError("ESCI title mismatch")
        docs = cache["docs"]
    lexical = TfidfVectorizer(sublinear_tf=True, dtype=np.float32)
    matrix = lexical.fit_transform(titles)
    dual = towers(Path("data/processed/esci/towers.pt"))
    d = dual.encode(torch.tensor([encode(t, 20) for t in titles]), dual.item)
    encoder = Multilingual(Path("data/raw/bge-small-en-v1.5"))
    groups = list(frame.groupby(["part", "q"], sort=False))
    qs = [k[1] for k, _ in groups]
    qvec = np.vstack(
        [
            encoder.encode(
                [
                    "Represent this sentence for searching relevant passages: " + q
                    for q in qs[i : i + 32]
                ]
            )
            for i in range(0, len(qs), 32)
        ]
    )
    qs_dual = dual.encode(torch.tensor([encode(q, 8) for q in qs]), dual.query)
    x = []
    y = []
    pools = []
    for i in range(0, len(groups), 64):
        a = qvec[i : i + 64] @ docs.T
        b = (lexical.transform(qs[i : i + 64]) @ matrix.T).toarray()
        c = (qs_dual[i : i + 64] @ d.T).numpy()
        for j, ((part, q), g) in enumerate(groups[i : i + 64]):
            grades = {pos[k]: v for k, v in zip(g["item"], g.y, strict=True)}
            scores = np.array([a[j], b[j], c[j]]).T
            if part == "train":
                x.extend(scores[list(grades)])
                y.extend(v == 3 for v in grades.values())
            else:
                ids = np.argsort(-scores, axis=0, kind="stable")[:210].T
                selected = np.unique(ids)
                pools.append((part, q, grades, ids, selected, scores[selected]))
    model = LogisticRegression(max_iter=500).fit(x, y)
    results = defaultdict(list)
    for part, q, grades, ids, selected, raw in pools:
        target = classify(q)
        adaptive = (
            (90, 180, 30)
            if target.brand or target.model
            else (210, 60, 30)
            if len(q.split()) >= 3
            else (150, 120, 30)
        )
        for method in ("rrf", "weighted", "calibrated", "adaptive"):
            quotas = adaptive if method == "adaptive" else (100, 100, 100)
            scores = defaultdict(float)
            for lane, (order, quota) in enumerate(zip(ids, quotas, strict=True)):
                for rank, k in enumerate(order[:quota]):
                    scores[k] += ((3, 1, 1)[lane] if method == "weighted" else 1) / (60 + rank)
            if method == "calibrated":
                pred = model.predict_proba(raw)[:, 1]
                scores = {k: p for k, p in zip(selected, pred, strict=True) if k in scores}
            ranked = sorted(scores, key=lambda k: (-scores[k], k))[:100]
            results[f"{part}_{method}"].append(
                [
                    recall_at_k(ranked, {k for k, v in grades.items() if v == 3}, 100),
                    ndcg_at_k(ranked, grades),
                ]
            )
    summary = {
        k: dict(queries=len(v), recall100=np.mean(v, 0)[0], ndcg10=np.mean(v, 0)[1])
        for k, v in results.items()
    }
    print(summary)
    (ROOT / "channel-budget.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
