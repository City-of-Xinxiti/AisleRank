"""Grouped losses and learned channel routing in the ESCI pool."""

import json

import duckdb
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from torch import nn
from torch.nn import functional as F

from aislerank.evaluation.search import OUT, evaluate
from aislerank.evaluation.snapshot import OUT as DEST


def loss(scores, grades, mode):
    if mode == "listnet":
        return -(grades.softmax(1) * scores.log_softmax(1)).sum(1).mean()
    order = grades.argsort(dim=1, descending=True, stable=True)
    logits = scores.gather(1, order)
    norm = torch.logcumsumexp(logits.flip(1), 1).flip(1)
    return ((norm - logits) * (grades.gather(1, order) >= 0)).sum(1).mean()


def run():
    torch.set_num_threads(4)
    frame = pd.read_parquet(OUT / "features.parquet")
    titles = dict(
        duckdb.sql("""select product_id,product_title from 'data/raw/esci/products.parquet'
    where product_locale='us' and product_id in (select item from frame)""").fetchall()
    )
    frame = frame[frame.part != "test"].reset_index(drop=True)
    dev = frame.part == "dev"
    features = torch.tensor(frame.iloc[:, 4:].values, dtype=torch.float)
    groups = list(frame[~dev].groupby("q").groups.values())
    start = int(dev.sum())
    indexes = nn.utils.rnn.pad_sequence(
        [torch.tensor(g.to_numpy()) for g in groups], batch_first=True, padding_value=-1
    )
    assert (frame.iloc[start:].part == "train").all()
    grades = torch.tensor(frame.y.values, dtype=torch.float)[indexes].masked_fill(indexes < 0, -100)
    results = {}
    for mode in ["listnet", "listmle"]:
        trials = []
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 1))
            opt = torch.optim.Adam(net.parameters(), lr=0.01)
            for _ in range(60):
                pred = net(features).flatten()[indexes].masked_fill(indexes < 0, -10000)
                value = loss(pred, grades, mode)
                opt.zero_grad()
                value.backward()
                opt.step()
            frame[mode] = net(features).detach().numpy().flatten()
            trials.append(evaluate(frame[dev], [mode])[mode]["ndcg10"])
        results[mode] = dict(ndcg10=np.mean(trials), std=np.std(trials), seeds=trials)
    # Character trigrams shared by the two DSSM projections.
    torch.manual_seed(42)
    vector = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 3), n_features=2048)

    def sparse(texts):
        x = vector.transform(texts).tocoo()
        return torch.sparse_coo_tensor(
            np.stack([x.row, x.col]), x.data, x.shape, dtype=torch.float, check_invariants=True
        )

    q = sparse(frame.q)
    d = sparse([titles[i] for i in frame["item"]])
    tower = nn.Sequential(nn.Linear(2048, 64), nn.Tanh(), nn.Linear(64, 32))
    opt = torch.optim.Adam(tower.parameters(), lr=0.002)
    for _ in range(6):
        s = F.cosine_similarity(tower(q), tower(d)) * 10
        value = loss(s[indexes].masked_fill(indexes < 0, -10000), grades, "listnet")
        opt.zero_grad()
        value.backward()
        opt.step()
    with torch.no_grad():
        frame["dssm"] = F.cosine_similarity(tower(q), tower(d)).numpy()
    torch.save(tower.state_dict(), DEST / "dssm.pt")
    channels = ["tf", "bm", "dssm"]
    ranks = frame.groupby("q")[channels].rank(ascending=False, method="first")
    rr = torch.tensor((60 / (60 + ranks)).values, dtype=torch.float)
    rr[:, :2] *= features[:, :2] > 0
    context = torch.tensor(
        np.stack(
            [
                frame.q.str.split().str.len() / 5,
                frame.q.str.contains(r"\d"),
                frame.groupby("q").cover.transform("max"),
            ],
            1,
        ),
        dtype=torch.float,
    )
    router = nn.Linear(3, 3)
    opt = torch.optim.Adam(router.parameters(), lr=0.03)
    for _ in range(80):
        weights = router(context).softmax(1)
        pred = (weights * rr).sum(1) * 10
        value = loss(pred[indexes].masked_fill(indexes < 0, -10000), grades, "listnet")
        opt.zero_grad()
        value.backward()
        opt.step()
    frame["learned"] = pred.detach().numpy()
    frame["equal"] = rr.mean(1).numpy()
    results.update(evaluate(frame[dev], ["learned", "equal", "dssm"]))
    results["mean_channel_share"] = weights[:start].mean(0).detach().tolist()
    torch.save(router.state_dict(), DEST / "router.pt")
    print(results)
    (DEST / "listwise.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
