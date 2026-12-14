"""CTR baselines on a fixed Criteo Click Logs shard."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from torch import nn


class CTR(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.embedding = nn.Embedding(39 * 512, 8)
        self.linear = nn.Embedding(39 * 512, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.embedding.weight, std=0.03)
        self.bias = nn.Parameter(torch.tensor(-3.0))
        self.deep = nn.Sequential(nn.Linear(312, 64), nn.ReLU(), nn.Linear(64, 1))
        self.cross = nn.ModuleList(nn.Linear(312, 1, bias=False) for _ in range(2))
        self.head = nn.Linear(312, 1)

    def forward(self, x):
        v = self.embedding(x)
        logit = self.bias + self.linear(x).sum(1).flatten()
        if self.mode in {"fm", "deepfm"}:
            logit = logit + 0.5 * (v.sum(1).square() - v.square().sum(1)).sum(1)
        flat = v.flatten(1)
        if self.mode in {"mlp", "deepfm", "dcn"}:
            logit = logit + self.deep(flat).flatten()
        if self.mode == "dcn":
            h = flat
            for layer in self.cross:
                h = h + flat * layer(h)
            logit = logit + self.head(h).flatten()
        return logit


def dataset():
    torch.set_num_threads(4)
    data = next(pq.ParquetFile("data/raw/criteo/day.parquet").iter_batches(60000)).to_pandas()
    y = torch.tensor(data.pop("label").values, dtype=torch.float32)
    fields = []
    for i, col in enumerate(data):
        values = data[col]
        if i < 13:
            values = np.floor(np.log1p(values.clip(lower=0)) * 4)
        fields.append(pd.util.hash_pandas_object(values, index=False).values % 512 + 512 * i)
    x = torch.tensor(np.stack(fields, axis=1).astype("int64"))
    return x, y


def run():
    x, y = dataset()
    report = {"train": 50000, "test": 10000, "test_positive": int(y[50000:].sum()), "seed": 42}
    for name in ("linear", "fm", "mlp", "deepfm", "dcn"):
        torch.manual_seed(42)
        model = CTR(name)
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        for _ in range(2):
            for batch in torch.randperm(50000).split(512):
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(model(x[batch]), y[batch])
                loss.backward()
                opt.step()
        torch.save(
            dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=2),
            f"data/processed/{name}.pt",
        )
        with torch.no_grad():
            p = model(x[50000:]).sigmoid().numpy()
        labels = y[50000:].numpy()
        report[name] = dict(
            auc=float(roc_auc_score(labels, p)),
            logloss=float(log_loss(labels, p)),
            brier=float(brier_score_loss(labels, p)),
        )
    print(report)
    Path("data/processed/ctr.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
