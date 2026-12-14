"""Matched retrieval pools for BERT mean pooling and BGE CLS."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k
from aislerank.evaluation.search import OUT
from aislerank.evaluation.snapshot import OUT as DEST
from aislerank.retrieval.multilingual import Multilingual


def run():
    frame = pd.read_parquet(OUT / "features.parquet")
    dev = frame[frame.part == "dev"]
    pairs = duckdb.sql("""select product_id,product_title from 'data/raw/esci/products.parquet'
        where product_locale='us' and product_id in (select item from frame) order by product_id""").fetchall()
    keys = np.array([i for i, _ in pairs])
    results = {}
    for name in ("bge-small-en-v1.5", "bert-base-uncased"):
        encoder = Multilingual(Path("data/raw") / name)
        encoder.cls = name.startswith("bge")

        def embed(texts, encoder=encoder):
            return np.vstack([encoder.encode(texts[i : i + 32]) for i in range(0, len(texts), 32)])

        cache = DEST / (name + ("-hidden" if not encoder.cls else "") + ".npz")
        if cache.exists() and np.array_equal(np.load(cache)["keys"], keys):
            docs = np.load(cache)["docs"]
        else:
            docs = embed([t for _, t in pairs])
            np.savez(cache, keys=keys, docs=docs)
        prefix = "Represent this sentence for searching relevant passages: " if encoder.cls else ""
        queries = embed([prefix + q for q in sorted(dev.q.unique())])
        metrics = []
        for (_, g), scores in zip(dev.groupby("q"), queries @ docs.T, strict=True):
            ids = keys[np.argsort(-scores, kind="stable")[:100]].tolist()
            metrics.append(
                [
                    recall_at_k(ids, set(g[g.y == 3]["item"]), 100),
                    ndcg_at_k(ids, dict(zip(g["item"], g.y, strict=True))),
                ]
            )
        results[name] = dict(
            recall100=np.mean(metrics, 0)[0], ndcg10=np.mean(metrics, 0)[1], bytes=docs.nbytes
        )
        print(name, results[name], flush=True)
        (DEST / "semantic.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
