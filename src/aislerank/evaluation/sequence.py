"""Next-parent prediction with causal attention and candidate-conditioned pooling."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from aislerank.evaluation.recommend import score, split


class Sequence(nn.Module):
    def __init__(self, n, mode):
        super().__init__()
        self.mode = mode
        self.item = nn.Embedding(n + 1, 16, padding_idx=0)
        self.position = nn.Embedding(10, 16)
        self.transformer = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True)
        self.din = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1))
        self.gru = nn.GRU(16, 16, batch_first=True)
        self.uvqk = nn.Linear(16, 64)
        self.out = nn.Linear(16, 16)
        self.norm = nn.LayerNorm(16)
        self.target = nn.Embedding(n + 1, 16)
        self.bias = nn.Embedding(n + 1, 1)
        nn.init.zeros_(self.bias.weight)
        if mode == "dien":
            self.evolution = nn.GRUCell(16, 16)

    def forward(self, h, items):
        x = self.item(h)
        v = self.target(items)
        mask = h != 0
        idx = mask.sum(1) - 1
        length = h.size(1)
        causal = torch.ones(length, length, dtype=torch.bool).triu(1)
        if self.mode == "dien":
            interests, _ = self.gru(x)
            attention = (
                (v @ interests.transpose(1, 2)).masked_fill(~mask[:, None], -torch.inf).softmax(-1)
            )
            z = torch.zeros_like(v)
            for j in range(length):
                event = interests[:, j, None].expand_as(v).reshape(-1, 16)
                updated = self.evolution(event, z.reshape(-1, 16)).reshape_as(v)
                z = z + attention[:, :, j, None] * (updated - z)
        elif self.mode == "din":
            a = x[:, None].expand(-1, v.size(1), -1, -1)
            b = v[:, :, None].expand_as(a)
            logits = self.din(torch.cat([a, b, a - b, a * b], -1)).squeeze(-1)
            z = (a * logits.masked_fill(~mask[:, None], -torch.inf).softmax(-1).unsqueeze(-1)).sum(
                2
            )
        else:
            if self.mode == "pool":
                z = x.sum(1) / mask.sum(1, keepdim=True)
            else:
                if self.mode == "sasrec":
                    x = self.transformer(
                        x + self.position(torch.arange(length)),
                        src_mask=causal,
                        src_key_padding_mask=~mask,
                    )
                if self.mode == "gru":
                    x, _ = self.gru(x)
                if self.mode == "hstu_small":
                    u, value, q, k = F.silu(self.uvqk(self.norm(x))).chunk(4, -1)
                    weights = F.silu(q @ k.transpose(1, 2) / 4).masked_fill(causal, 0)
                    x = x + self.out(u * self.norm(weights @ value))
                z = x[torch.arange(len(h)), idx]
            z = z[:, None]
        return (z * v).sum(-1) + self.bias(items).squeeze(-1)


def run():
    torch.set_num_threads(4)
    catalog, _, histories, targets, cutoff = split(Path("data/processed/search_sample"))
    keys = sorted({p.product_id for p in catalog})
    index = {k: i + 1 for i, k in enumerate(keys)}

    def pad(history):
        return ([index[i] for i in history[-10:]] + [0] * 10)[:10]

    pairs = [
        (pad(hist[:j]), index[hist[j]]) for hist in histories.values() for j in range(1, len(hist))
    ]
    h = torch.tensor([a for a, _ in pairs])
    y = torch.tensor([b for _, b in pairs])
    test = torch.tensor([pad(histories[u]) for u in targets])
    results = {"cutoff": cutoff, "train_pairs": len(pairs), "seed": 42}
    for mode in ["pool", "gru", "din", "sasrec", "hstu_small", "dien"]:
        torch.manual_seed(42)
        model = Sequence(len(keys), mode)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(8):
            for b in torch.randperm(len(h)).split(128):
                candidates = torch.cat(
                    [y[b, None], torch.randint(1, len(keys) + 1, (len(b), 32))], 1
                )
                logits = model(h[b], candidates)
                logits[:, 1:] = logits[:, 1:].masked_fill(
                    candidates[:, 1:] == y[b, None], -torch.inf
                )
                loss = F.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long))
                if mode == "dien":
                    interests, _ = model.gru(model.item(h[b]))
                    valid = h[b, 1:] != 0
                    if valid.any():
                        pos = model.item(h[b, 1:][valid])
                        neg = model.item(torch.randint(1, len(keys) + 1, (len(pos),)))
                        loss = (
                            loss
                            + 0.1
                            * F.softplus((interests[:, :-1][valid] * (neg - pos)).sum(1)).mean()
                        )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = torch.cat(
                [
                    torch.cat(
                        [
                            model(batch, items.expand(len(batch), -1))
                            for items in torch.arange(1, len(keys) + 1).split(256)
                        ],
                        1,
                    )
                    for batch in test.split(32)
                ]
            )
        preds = {}
        for u, row in zip(targets, scores, strict=True):
            row[[index[i] - 1 for i in histories[u]]] = -torch.inf
            preds[u] = [keys[i] for i in row.topk(10).indices.tolist()]
        results[mode] = score(preds, targets)
        for name, condition in [("single", 1), ("multiple", 2)]:
            subset = {u: ids for u, ids in preds.items() if min(len(histories[u]), 2) == condition}
            if subset:
                results[mode][name] = score(subset, targets)
        torch.save(dict(keys=keys, model=model.state_dict()), f"data/processed/{mode}.pt")
    print(results)
    Path("data/processed/sequence.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
