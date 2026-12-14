"""Criteo feature interaction, prequential updates and export parity."""

import json
import time
from copy import deepcopy

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F

from aislerank.evaluation.ctr import CTR, dataset
from aislerank.evaluation.snapshot import OUT


class Click(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.embedding = nn.Embedding(39 * 512, 8)
        nn.init.normal_(self.embedding.weight, std=0.03)
        self.deep = nn.Sequential(nn.Linear(312, 64), nn.ReLU(), nn.Linear(64, 1))
        if name == "wide_deep":
            self.wide = nn.Embedding(39 * 512, 1)
            nn.init.zeros_(self.wide.weight)
        if name == "dcnv2":
            self.cross = nn.ModuleList(
                nn.Sequential(nn.Linear(312, 16, bias=False), nn.Linear(16, 312)) for _ in range(2)
            )
            self.out = nn.Linear(312, 1)
        if name == "dlrm":
            self.bottom = nn.Sequential(nn.Linear(104, 32), nn.ReLU(), nn.Linear(32, 8))
            self.top = nn.Sequential(nn.Linear(359, 64), nn.ReLU(), nn.Linear(64, 1))
            self.register_buffer("indices", torch.tril_indices(27, 27, -1))

    def forward(self, x):
        v = self.embedding(x)
        if self.name == "dlrm":
            dense = self.bottom(v[:, :13].flatten(1))
            fields = torch.cat([dense[:, None], v[:, 13:]], 1)
            dots = fields @ fields.transpose(1, 2)
            return (
                self.top(torch.cat([dense, dots[:, self.indices[0], self.indices[1]]], 1)).flatten()
                - 3
            )
        flat = v.flatten(1)
        y = self.deep(flat).flatten() - 3
        if self.name == "wide_deep":
            return y + self.wide(x).sum(1).flatten()
        h = flat
        for layer in self.cross:
            h = h + flat * layer(h)
        return y + self.out(h).flatten()


def fit(model, x, y, epochs=2):
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(x[i]), y[i]).backward()
            opt.step()


def latency(predict):
    times = []
    for _ in range(51):
        start = time.perf_counter()
        predict()
        times.append(time.perf_counter() - start)
    return {
        "p95_ms": float(np.percentile(times[1:], 95) * 1000),
        "batches_per_s": 1 / np.mean(times[1:]),
    }


def run():
    x, y = dataset()
    report = {}
    for name in ("deepfm", "dlrm", "dcnv2", "wide_deep"):
        torch.manual_seed(42)
        model = CTR(name) if name == "deepfm" else Click(name)
        fit(model, x[:50000], y[:50000])
        with torch.no_grad():
            p = model(x[50000:]).sigmoid().numpy()
            report[name] = dict(
                auc=roc_auc_score(y[50000:], p),
                logloss=log_loss(y[50000:], p),
                params=sum(t.numel() for t in model.parameters()),
                **latency(lambda model=model: model(x[:64])),
            )
    frozen = deepcopy(model)
    path = OUT / "click" / "1" / "model.onnx"
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.onnx.export(
        model.eval(),
        x[:8],
        str(path),
        input_names=["fields"],
        output_names=["logits"],
        dynamic_axes={"fields": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), opts)

    def infer(batch):
        return session.run(None, {"fields": batch.numpy()})[0]

    actual = infer(x[-1000:])
    expected = model(x[-1000:]).detach().numpy()
    np.testing.assert_allclose(expected, actual, rtol=1e-4, atol=1e-5)
    report["onnx"] = dict(
        error=float(abs(actual - expected).max()),
        top10=len(set(actual.argsort()[-10:]) & set(expected.argsort()[-10:])) / 10,
    )
    for size in (1, 8, 64, 256):
        report["onnx"][str(size)] = latency(lambda size=size: infer(x[:size]))
    report["updates"] = []
    for start in range(50000, 60000, 2000):
        batch = slice(start, start + 2000)

        def measure(m, ids):
            return float(F.binary_cross_entropy_with_logits(m(x[ids]), y[ids]).detach())

        entry = {"frozen": measure(frozen, batch), "before": measure(model, batch)}
        replay = torch.cat([torch.arange(start, start + 2000), torch.randint(0, 50000, (2000,))])
        begin = time.perf_counter()
        fit(model, x[replay], y[replay], 1)
        entry.update(
            seconds=time.perf_counter() - begin,
            history_delta=measure(model, slice(0, 5000)) - measure(frozen, slice(0, 5000)),
        )
        report["updates"].append(entry)
        torch.save(model.state_dict(), OUT / f"update-{start}.pt")
    print(report)
    (OUT / "operations.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
