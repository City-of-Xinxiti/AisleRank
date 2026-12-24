"""Exposure click and joint click-conversion models with user-disjoint holdout."""

import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn


class Multi(nn.Module):
    def __init__(self, kind, tasks=2):
        super().__init__()
        self.kind = kind
        self.tasks = tasks
        self.embed = nn.Embedding(10240, 6)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(60, 16), nn.ReLU()) for _ in range(4))
        self.heads = nn.ModuleList(nn.Linear(16, 1) for _ in range(tasks))
        self.gates = nn.ModuleList(nn.Linear(60, 4) for _ in range(tasks))

    def forward(self, fields):
        x = self.embed(fields).flatten(1)
        h = torch.stack([layer(x) for layer in self.experts], 1)
        out = []
        for i in range(self.tasks):
            if self.kind in {"ple", "mmoe"}:
                gate = self.gates[i](x)
                if self.kind == "ple" and i < 2:
                    gate[:, 1 - i] = -torch.inf
                hidden = (gate.softmax(1)[:, :, None] * h).sum(1)
            else:
                hidden = h[:, i if self.kind == "separate" else 0]
            out.append(self.heads[i](hidden).sigmoid())
        if self.kind == "esmm":
            out[1] = out[0] * out[1]
        return torch.cat(out, 1)


def run(weight=1.0, prefix=""):
    torch.set_num_threads(4)
    df = pd.read_csv("data/raw/criteo/attribution.tsv.gz", sep="\t", nrows=160000)
    x = torch.tensor(
        df[["campaign"] + [f"cat{i}" for i in range(1, 10)]].values % 1024
    ) + 1024 * torch.arange(10)
    y = torch.tensor(df[["click", "conversion"]].values, dtype=torch.float)
    y[:, 1] *= y[:, 0]
    test = torch.tensor((df.uid % 5 == 0).values)
    train = torch.where(~test)[0]
    report = {
        "train": len(train),
        "test": int(test.sum()),
        "test_positives": y[test].sum(0).tolist(),
    }
    for kind in ["separate", "esmm", "mmoe", "ple"]:
        torch.manual_seed(42)
        model = Multi(kind)
        opt = torch.optim.AdamW(model.parameters(), lr=0.005)
        for b in train[torch.randperm(len(train))].split(512):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy(
                model(x[b]), y[b], weight=torch.tensor([1.0, weight])
            )
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = model(x[test]).numpy()
        report[kind] = {}
        for i, label in enumerate(["click", "click_and_conversion"]):
            truth = y[test, i].numpy()
            report[kind][label] = dict(
                auc=float(roc_auc_score(truth, pred[:, i])),
                logloss=float(log_loss(truth, pred[:, i])),
            )
        torch.save(model.state_dict(), f"data/processed/{prefix}{kind}.pt")
    print(report)
    Path(f"data/processed/{prefix}multitask.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    run()
