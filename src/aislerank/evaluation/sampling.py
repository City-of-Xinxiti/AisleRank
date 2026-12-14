"""Pairwise logistic ranking with random versus high-scoring judged negatives."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aislerank.evaluation.search import OUT, evaluate


def run():
    frame = pd.read_parquet(OUT / "features.parquet")
    x = frame.iloc[:, 4:].to_numpy()
    report = {}
    for strategy in ["random", "hard"]:
        rng = np.random.default_rng(42)
        pairs = []
        for _, g in frame[frame.part == "train"].groupby("q"):
            negatives = g[g.y == 0]
            if negatives.empty:
                continue
            for i in g[g.y == 3].index:
                j = rng.choice(negatives.index) if strategy == "random" else negatives.bm.idxmax()
                pairs.append(x[i] - x[j])
        diff = np.stack(pairs)
        model = make_pipeline(StandardScaler(), LogisticRegression(fit_intercept=False))
        model.fit(np.vstack([diff, -diff]), np.repeat([1, 0], len(pairs)))
        dev = frame[frame.part == "dev"].copy()
        dev["pairwise"] = model.decision_function(x[dev.index])
        report[strategy] = dict(pairs=len(pairs), **evaluate(dev, columns=["pairwise"])["pairwise"])
    print(report)
    (OUT / "sampling.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
