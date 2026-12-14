"""Development-only search diagnostics with fixed candidates and query weights."""

import json

import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from aislerank.evaluation.search import OUT, evaluate


def run():
    frame = pd.read_parquet(OUT / "features.parquet")
    train = frame[frame.part == "train"]
    dev = frame[frame.part == "dev"].copy()
    titles = dict(
        duckdb.sql(
            "select product_id,product_title from 'data/raw/esci/products.parquet' where product_locale='us' and product_id in (select item from frame)"
        ).fetchall()
    )
    items = frame["item"].unique()
    docs = [titles[i] or "" for i in items]
    positions = {item: i for i, item in enumerate(items)}
    for repeats in (1, 2):
        vector = TfidfVectorizer(
            strip_accents="unicode",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w[\w-]*\b",
            sublinear_tf=True,
            stop_words="english",
        )
        matrix = vector.fit_transform([" ".join([s] * repeats) for s in docs])
        rows = matrix[dev["item"].map(positions).to_numpy()]
        dev[f"title{repeats}"] = rows.multiply(vector.transform(dev.q)).sum(1).A1
    assert np.allclose(dev.title2, dev.tf)
    cols = frame.columns[4:]
    for name, subset in [
        ("all", cols),
        ("no_bm25", cols.drop("bm")),
        ("no_tfidf", cols.drop("tf")),
        ("lexical_only", ["tf", "bm"]),
    ]:
        model = LogisticRegression(max_iter=500).fit(train[subset], train.y == 3)
        dev[name] = model.predict_proba(dev[subset])[:, 1]
    report = {
        "counts": {},
        "dev": evaluate(dev, columns=["all", "no_bm25", "no_tfidf", "lexical_only"]),
    }
    for name, group in frame.groupby("part"):
        maximum = group.groupby("q").y.max()
        report["counts"][name] = {
            "no_exact": int((maximum < 3).sum()),
            "zero_gain": int((maximum == 0).sum()),
        }
    for name in ["title1", "title2"]:
        dev["tf"] = dev[name]
        report["dev"][name] = evaluate(dev, columns=["tf"])["tf"]
    positive = dev.y == 3
    tf = dev.tf > 0
    bm = dev.bm > 0
    report["exact_pairs"] = dict(
        total=int(positive.sum()),
        both=int((positive & tf & bm).sum()),
        tf_only=int((positive & tf & ~bm).sum()),
        bm_only=int((positive & ~tf & bm).sum()),
        missed=int((positive & ~tf & ~bm).sum()),
    )
    print(report)
    (OUT / "ablation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
