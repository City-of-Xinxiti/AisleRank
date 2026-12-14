"""Listwise learning and group features for fixed judged pools and live candidates."""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from aislerank.ranking.catalog_rank import bootstrap, features

NAMES = [
    "cosine",
    "coverage",
    "precision",
    "phrase",
    "length",
    "query_length",
    "bigram",
    "prefix",
    "model",
    "bm25",
    "cos_rank",
    "bm_rank",
    "interaction",
    "attribute",
    "cos_gap",
]


def group_features(q, titles, cos):
    from aislerank.retrieval.query import ATTRS

    tokens = [re.findall(r"[^\W_]+", t.casefold()) for t in titles]
    docs = [Counter(t) for t in tokens]
    n = len(titles)
    df = Counter(w for d in docs for w in d.keys())
    avg = max(1, np.mean([len(t) for t in tokens]))
    words = set(re.findall(r"[^\W_]+", q.casefold()))
    attrs = {w for w in ATTRS if w in q}
    bm = np.array(
        [
            sum(
                np.log1p((n - df[w] + 0.5) / (df[w] + 0.5))
                * 2.2
                * d[w]
                / (d[w] + 1.2 * (0.25 + 0.75 * len(t) / avg))
                for w in words
                if w in d
            )
            for d, t in zip(docs, tokens, strict=True)
        ]
    )

    def ranks(values):
        return (np.searchsorted(np.sort(values), values, side="right")) / n

    a, b = ranks(cos), ranks(bm)
    peak = max(cos)
    return np.asarray(
        [
            features(q, t, s)
            + [bm[i], a[i], b[i], a[i] * b[i], sum(w in t.casefold() for w in attrs), s - peak]
            for i, (t, s) in enumerate(zip(titles, cos, strict=True))
        ]
    )


def run():
    import duckdb
    import lightgbm as lgb
    import torch
    from torch import nn

    from aislerank.evaluation.listwise import loss
    from aislerank.evaluation.metrics import ndcg_at_k
    from aislerank.ranking.encoders import CrossEncoder, encode
    from aislerank.retrieval.multilingual import Multilingual

    root = Path("data/processed/v4")
    frame = duckdb.sql("""select part,q,item,y,product_title title from 'data/processed/esci/features.parquet'
        join 'data/raw/esci/products.parquet' on item=product_id where product_locale='us' order by part,q,item""").df()
    with np.load(root / "bge-small-en-v1.5.npz") as data:
        vectors = dict(zip(data["keys"], data["docs"], strict=True))
    model = Multilingual(Path("data/raw/bge-small-en-v1.5"))
    torch.set_num_threads(3)
    cross = CrossEncoder()
    cross.load_state_dict(
        torch.load("data/processed/esci/cross.pt", map_location="cpu", weights_only=True)
    )
    cross.eval()
    x = []
    logits = []
    for (_, q), g in frame.groupby(["part", "q"], sort=False):
        v = model.encode(["Represent this sentence for searching relevant passages: " + q])[0]
        x.extend(group_features(q, g.title.tolist(), np.array([vectors[k] @ v for k in g["item"]])))
        with torch.no_grad():
            logits.extend(
                cross(
                    torch.tensor([encode(q, 8)] * len(g)),
                    torch.tensor([encode(t, 20) for t in g.title]),
                ).tolist()
            )
    x = np.asarray(x)
    train = frame.part == "train"
    groups = list(frame[train].groupby("q", sort=False).indices.values())
    y = frame.y[train].to_numpy()
    xx = x[train]
    train_input = torch.tensor(
        ((xx - xx.mean(0)) / np.maximum(xx.std(0), 1e-6)), dtype=torch.float32
    )
    scores = {"bge": x[:, 0], "cross": np.asarray(logits)}
    weight = np.ones(len(y))
    for ids in groups:
        hard = ids[(y[ids] == 0) & ((xx[ids, 10] > 0.8) | (xx[ids, 11] > 0.8))]
        weight[hard] = 2
    report = {"hard_negatives": int((weight > 1).sum())}
    for mode, columns in [("original_features", 9), ("full", 15), ("weighted", 15)]:
        ranker = lgb.LGBMRanker(
            n_estimators=55,
            num_leaves=9,
            learning_rate=0.04,
            random_state=42,
            n_jobs=3,
            verbosity=-1,
        )
        ranker.fit(
            xx[:, :columns],
            y,
            group=list(map(len, groups)),
            sample_weight=weight if mode == "weighted" else None,
        )
        scores[mode] = ranker.booster_.predict(x[:, :columns], num_threads=1)
        if mode == "full":
            ranker.booster_.save_model(str(root / "group-full.txt"))
        if mode == "weighted":
            ranker.booster_.save_model(str(root / "group-rank.txt"))
            contrib = ranker.booster_.predict(
                x[frame.part == "dev"], pred_contrib=True, num_threads=3
            )
            report["mean_abs_tree_shap"] = dict(
                zip(NAMES, abs(contrib[:, :-1]).mean(0), strict=True)
            )
    inputs = torch.tensor((x - xx.mean(0)) / np.maximum(xx.std(0), 1e-6), dtype=torch.float32)
    ids = nn.utils.rnn.pad_sequence(
        [torch.tensor(i) for i in groups], batch_first=True, padding_value=-1
    )
    target = torch.tensor(y, dtype=torch.float32)[ids].masked_fill(ids < 0, -100)
    for mode in ("listnet", "listmle"):
        torch.manual_seed(42)
        net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(60):
            pred = net(train_input).flatten()[ids].masked_fill(ids < 0, -10000)
            objective = loss(pred, target, mode)
            opt.zero_grad()
            objective.backward()
            opt.step()
        scores[mode] = net(inputs).detach().numpy().flatten()
    for part in ("dev", "test"):
        values = {k: [] for k in scores}
        for _, g in frame[frame.part == part].groupby("q"):
            labels = dict(zip(g["item"], g.y, strict=True))
            for k, s in scores.items():
                ranked = g["item"].iloc[np.argsort(-s[g.index], kind="stable")].tolist()
                values[k].append(ndcg_at_k(ranked, labels))
        report[part] = {
            k: dict(ndcg10=np.mean(v), ci95=bootstrap(np.array(v) - values["bge"]))
            for k, v in values.items()
        }
    print(report)
    (root / "group-rank.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
