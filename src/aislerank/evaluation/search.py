"""Reproduce the US ESCI judged-pool experiment from the workspace root."""

import json
import time
from pathlib import Path

import duckdb
import numpy as np
from lightgbm import LGBMRanker
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k
from aislerank.ranking.reranker import features
from aislerank.retrieval.hybrid import Hybrid
from aislerank.schemas.catalog import Product

OUT = Path("data/processed/esci")


def dataset():
    OUT.mkdir(exist_ok=True, parents=True)
    rows = duckdb.sql("""
    WITH examples AS (
      SELECT lower(trim(query)) AS q, product_id,esci_label,split
      FROM 'data/raw/esci/examples.parquet' WHERE product_locale='us' AND small_version=1
    ), queries AS (
      SELECT q,min(split) AS part FROM examples GROUP BY q HAVING count(distinct split)=1
    ), selected AS (
      SELECT *,row_number() OVER(PARTITION BY part ORDER BY md5(q)) AS n FROM queries
    )
    SELECT CASE WHEN part='test' THEN 'test' WHEN n<=1000 THEN 'train' ELSE 'dev' END AS subset,
      q,product_id,coalesce(product_title,''),max(case esci_label when 'E' then 3 when 'S' then 2 when 'C' then 1 else 0 end)
    FROM examples JOIN selected USING(q) JOIN 'data/raw/esci/products.parquet' USING(product_id)
    WHERE product_locale='us' AND n<=if(part='test',200,1200)
    GROUP BY ALL ORDER BY subset,q,product_id
    """).fetchall()
    titles = {i: t for _, _, i, t, _ in rows}
    products = [
        Product(
            product_id=i, title=t or "商品名称缺失", source=dict(dataset="esci:us", record_id=i)
        )
        for i, t in titles.items()
    ]
    engine = Hybrid()
    engine.fit(products)
    from itertools import groupby

    samples = []
    times = []
    for (part, q), group in groupby(rows, lambda x: x[:2]):
        start = time.perf_counter()
        a, b = [{c.product_id: c.score for c in e.search(q, None)} for e in engine.channels]
        times.append((time.perf_counter() - start) * 1000)
        for _, _, i, t, y in group:
            samples.append((part, q, i, y, *features(q, t, a.get(i, 0), b.get(i, 0))))
    import pandas as pd

    df = pd.DataFrame(samples, columns="part q item y tf bm cover precision phrase length".split())
    df.to_parquet(OUT / "features.parquet", index=False)
    return df, np.percentile(times, [50, 95]).tolist()


def train(frame):
    x = frame.iloc[:, 4:].to_numpy()
    y = frame.y.to_numpy()
    groups = frame.q.to_numpy()
    labels = y == 3

    def fit(idx, target, save=False):
        lr = LogisticRegression(max_iter=500).fit(x[idx], labels[idx])
        tree = GradientBoostingClassifier(n_estimators=35, random_state=42).fit(x[idx], labels[idx])
        ranker = LGBMRanker(n_estimators=35, num_leaves=12, random_state=42, verbosity=-1, n_jobs=2)
        ranker.fit(x[idx], y[idx], group=np.unique(groups[idx], return_counts=True)[1])
        if save:
            ranker.booster_.save_model(str(OUT / "ranker.txt"))
        return np.column_stack(
            [
                lr.predict_proba(x[target])[:, 1],
                tree.predict_proba(x[target])[:, 1],
                ranker.predict(x[target]),
            ]
        )

    train_idx = np.where(frame.part == "train")[0]
    valid_idx = np.where(frame.part != "train")[0]
    oof = np.full((len(train_idx), 3), np.nan)
    for a, b in GroupKFold(5).split(x[train_idx], groups=groups[train_idx]):
        oof[b] = fit(train_idx[a], train_idx[b])
    assert np.isfinite(oof).all()
    pred = fit(train_idx, valid_idx, True)
    result = frame.iloc[valid_idx].copy()
    result[["lr", "gbdt", "lambda"]] = pred
    result["stack"] = LogisticRegression().fit(oof, labels[train_idx]).predict_proba(pred)[:, 1]
    result["platt"] = (
        LogisticRegression().fit(oof[:, 2:], labels[train_idx]).predict_proba(pred[:, 2:])[:, 1]
    )
    result["isotonic"] = (
        IsotonicRegression(out_of_bounds="clip")
        .fit(oof[:, 2], labels[train_idx])
        .predict(pred[:, 2])
    )
    return result


def evaluate(frame, columns=None):
    scores = {}
    frame = frame.copy()
    frame["rrf"] = sum(
        (frame[c] > 0) / (60 + frame.groupby("q")[c].rank(ascending=False, method="first"))
        for c in ["tf", "bm"]
    )
    for col in columns or ["tf", "bm", "rrf", "lr", "gbdt", "lambda", "stack", "platt", "isotonic"]:
        metrics = []
        for _, g in frame.groupby("q"):
            values = dict(zip(g["item"], g.y, strict=True))
            pos = {k for k, v in values.items() if v == 3}
            if col in ("tf", "bm", "rrf"):
                g = g[g[col] > 0]
            ids = g["item"].to_numpy()[np.argsort(-g[col].to_numpy(), kind="stable")].tolist()
            metrics.append(
                [
                    ndcg_at_k(ids, values),
                    recall_at_k(ids, pos),
                    next((1 / j for j, i in enumerate(ids[:10], 1) if i in pos), 0),
                ]
            )
        row = dict(
            zip(
                ["ndcg10", "exact_recall10", "exact_mrr10"],
                np.mean(metrics, axis=0).round(5).tolist(),
                strict=True,
            )
        )
        if col in ["lr", "gbdt", "stack", "platt", "isotonic"]:
            p = frame[col].to_numpy()
            y = frame.y.to_numpy() == 3
            bins = np.minimum((10 * p).astype(int), 9)
            row.update(
                auc=roc_auc_score(y, p),
                brier=brier_score_loss(y, p),
                logloss=log_loss(y, p),
                ece=sum(abs((p[bins == b] - y[bins == b]).sum()) for b in range(10)) / len(p),
            )
        scores[col] = row
    return scores


if __name__ == "__main__":
    frame, latency = dataset()
    predictions = train(frame)
    report = dict(
        seed=42,
        protocol="ESCI US small, title only, judged pool, E/S/C/I=3/2/1/0, macro, cutoff 10",
        queries=frame.groupby("part").q.nunique().to_dict(),
        pairs=len(frame),
        retrieval_ms_p50_p95=latency,
    )
    for split, group in predictions.groupby("part"):
        report[split] = evaluate(group)
    print(json.dumps(report, indent=2))
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
