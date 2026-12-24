"""Small supervised late interaction, sparse expansion and distillation comparisons."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aislerank.evaluation.metrics import ndcg_at_k
from aislerank.ranking.encoders import CrossEncoder, encode


class Matcher(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(512, 24, padding_idx=0)
        self.encoder = nn.TransformerEncoderLayer(24, 2, 48, batch_first=True)
        self.bias = nn.Parameter(torch.tensor(-1.0))

    def vector(self, x):
        h = self.encoder(self.embed(x), src_key_padding_mask=x == 0)
        if self.kind == "late":
            return F.normalize(h, dim=-1).masked_fill((x == 0).unsqueeze(-1), 0)
        z = h @ self.embed.weight.T / 5
        return (z.masked_fill((x == 0).unsqueeze(-1), -10).amax(1) - 1.5).relu().log1p()

    def forward(self, q, d):
        a, b = self.vector(q), self.vector(d)
        if self.kind == "late":
            sim = a @ b.transpose(1, 2)
            return (sim.masked_fill(d[:, None] == 0, -2).amax(-1) * (q != 0)).sum(1) + self.bias
        return (a * b).sum(1) + self.bias


def run():
    import duckdb
    import pandas as pd

    from aislerank.evaluation.search import OUT

    torch.manual_seed(42)
    torch.set_num_threads(4)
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
    soft = torch.zeros_like(y)
    teacher = CrossEncoder()
    teacher.load_state_dict(torch.load(OUT / "cross.pt", weights_only=True))
    teacher.eval()
    with torch.no_grad():
        for b in train.split(256):
            soft[b] = teacher(q[b], d[b]).sigmoid()
    q = torch.where(q == 0, 0, q % 511 + 1)
    d = torch.where(d == 0, 0, d % 511 + 1)
    report = {}
    for name in ["late", "late_distilled", "sparse"]:
        torch.manual_seed(42)
        model = Matcher(name.split("_")[0])
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        labels = (y + soft) / 2 if name == "late_distilled" else y
        for batch in train[torch.randperm(len(train))].split(128):
            opt.zero_grad()
            pred = model(q[batch], d[batch])
            loss = F.binary_cross_entropy_with_logits(pred, labels[batch])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            subset = frame.iloc[test.numpy()].copy()
            subset["pred"] = torch.cat([model(q[b], d[b]) for b in test.split(128)]).numpy()
        gains = [
            ndcg_at_k(
                g.sort_values("pred", ascending=False)["item"].tolist(),
                dict(zip(g["item"], g.y, strict=True)),
            )
            for _, g in subset.groupby("q")
        ]
        report[name] = dict(
            ndcg10=float(np.mean(gains)), parameters=sum(p.numel() for p in model.parameters())
        )
        torch.save(model.state_dict(), OUT / (name + ".pt"))
    print(report)
    Path("data/processed/matching.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
