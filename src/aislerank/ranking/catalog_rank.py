"""Portable query/title features shared by ESCI and full-catalog inference."""

import re

import numpy as np


def features(query, title, similarity):
    q = re.findall(r"[^\W_]+", query.casefold())
    t = re.findall(r"[^\W_]+", title.casefold())
    common = set(q) & set(t)
    bigrams = set(zip(q, q[1:], strict=False))
    return [
        similarity,
        len(common) / max(1, len(set(q))),
        len(common) / max(1, len(set(t))),
        int(" ".join(q) in " ".join(t)),
        len(t),
        len(q),
        len(bigrams.intersection(zip(t, t[1:], strict=False))) / max(1, len(bigrams)),
        sum(w in t[:5] for w in q) / max(1, len(q)),
        sum(w in common for w in q if any(c.isdigit() for c in w)),
    ]


def bootstrap(diff):
    rng = np.random.default_rng(42)
    return np.percentile(
        [rng.choice(diff, len(diff)).mean() for _ in range(1000)], [2.5, 97.5]
    ).tolist()


def train():
    import json
    from pathlib import Path

    import duckdb
    import lightgbm as lgb

    from aislerank.evaluation.metrics import ndcg_at_k
    from aislerank.retrieval.multilingual import Multilingual

    root = Path("data/processed/v4")
    frame = duckdb.sql("""select part,q,item,y,product_title title from 'data/processed/esci/features.parquet'
       join 'data/raw/esci/products.parquet' on item=product_id where product_locale='us' order by part,q,item""").df()
    with np.load(root / "bge-small-en-v1.5.npz") as data:
        vectors = dict(zip(data["keys"], data["docs"], strict=True))
    encoder = Multilingual(Path("data/raw/bge-small-en-v1.5"))
    x = []
    for query, group in frame.groupby(["part", "q"], sort=False):
        q = query[1]
        v = encoder.encode(["Represent this sentence for searching relevant passages: " + q])[0]
        x.extend(
            features(q, t, v @ vectors[i]) for i, t in zip(group["item"], group.title, strict=True)
        )
    x = np.asarray(x)
    subset = frame.part == "train"
    model = lgb.LGBMRanker(
        n_estimators=80, learning_rate=0.05, num_leaves=15, random_state=42, n_jobs=4, verbosity=-1
    )
    model.fit(
        x[subset], frame.y[subset], group=frame[subset].groupby("q", sort=False).size().to_list()
    )
    model.booster_.save_model(str(root / "catalog-ltr.txt"))
    scores = model.booster_.predict(x, num_threads=1)
    report = {}
    for part in ("dev", "test"):
        values = []
        for _, g in frame[frame.part == part].groupby("q"):
            labels = dict(zip(g["item"], g.y, strict=True))
            values.append(
                [
                    ndcg_at_k(
                        g["item"].iloc[np.argsort(-s[g.index], kind="stable")].tolist(), labels
                    )
                    for s in (x[:, 0], scores)
                ]
            )
        base, rank = np.array(values).T
        report[part] = dict(
            queries=len(values),
            bge_ndcg10=base.mean(),
            ltr_ndcg10=rank.mean(),
            delta_ci95=bootstrap(rank - base),
        )
    print(report)
    (root / "catalog-ltr.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
