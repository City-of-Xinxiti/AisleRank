"""MMR and greedy DPP selection over fixed ESCI candidates."""

import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from aislerank.evaluation.metrics import ndcg_at_k


def select(sim, relevance, method, k=10):
    chosen = []
    available = np.ones(len(sim), dtype=bool)
    quality = np.exp(relevance)
    kernel = quality[:, None] * (sim + np.eye(len(sim)) * 1e-6) * quality[None, :]
    for _ in range(min(k, len(sim))):
        scores = relevance.copy()
        if method == "mmr" and chosen:
            scores = 0.7 * scores - 0.3 * sim[:, chosen].max(axis=1)
        if method == "dpp":
            scores = np.diag(kernel)
        idx = int(np.argmax(np.where(available, scores, -np.inf)))
        chosen.append(idx)
        available[idx] = False
        if method == "dpp":
            kernel -= np.outer(kernel[:, idx], kernel[idx, :]) / max(kernel[idx, idx], 1e-10)
    return chosen


def run():
    df = duckdb.sql("""select q,item,y,bm,product_title from 'data/processed/esci/features.parquet'
        join 'data/raw/esci/products.parquet' on item=product_id where part='dev' and product_locale='us'
        order by q,item""").df()
    xs = TfidfVectorizer().fit_transform(df.product_title.fillna(""))
    report = {}
    for method in ["relevance", "mmr", "dpp"]:
        results = []
        for _, g in df.groupby("q"):
            docs = xs[g.index]
            sim = (docs @ docs.T).toarray()
            ids = select(sim, g.bm.to_numpy() / max(g.bm.max(), 1e-6), method)
            chunk = sim[np.ix_(ids, ids)]
            results.append(
                [
                    ndcg_at_k(g.iloc[ids]["item"].tolist(), dict(zip(g["item"], g.y, strict=True))),
                    float(np.triu(chunk, 1).sum() * 2 / max(len(ids) * (len(ids) - 1), 1)),
                ]
            )
        report[method] = dict(
            zip(["ndcg10", "mean_similarity"], np.mean(results, axis=0).tolist(), strict=True)
        )
    Path("data/processed/diversity.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
