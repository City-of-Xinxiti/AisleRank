"""Small residual-quantized catalog and constrained next-code transformer."""

import json
from pathlib import Path

import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.nn import functional as F

from aislerank.evaluation.recommend import score, split


class Quantizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(64, 24)
        self.books = nn.Parameter(torch.randn(3, 32, 24) * 0.04)
        self.decoder = nn.Linear(24, 64)

    def forward(self, x):
        z = self.encoder(x)
        residual = z
        codes = []
        penalty = 0
        for book in self.books:
            i = torch.cdist(residual, book).argmin(1)
            codes.append(i)
            v = book[i]
            penalty = (
                penalty + F.mse_loss(v, residual.detach()) + 0.25 * F.mse_loss(v.detach(), residual)
            )
            residual = residual - v.detach()
        estimate = self.decoder(z - residual.detach())
        return torch.stack(codes, 1), F.mse_loss(x, estimate), penalty


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(96, 32)
        self.pos = nn.Embedding(6, 32)
        self.block = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True)
        self.head = nn.Linear(32, 32)

    def forward(self, history, target):
        seq = torch.cat([history, target[:, :2]], 1)
        steps = torch.arange(5)
        h = self.token(seq + 32 * (steps % 3)) + self.pos(steps)
        return self.head(self.block(h, src_mask=torch.ones(5, 5, dtype=torch.bool).triu(1))[:, 2:])


def run(v4=False):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    catalog, _, histories, targets, _ = split(Path("data/processed/search_sample"))
    titles = {p.product_id: p.title for p in catalog}
    keys = list(titles)
    idx = {k: i for i, k in enumerate(keys)}
    tf = TfidfVectorizer(stop_words="english").fit_transform(titles.values())
    x = F.normalize(
        torch.tensor(TruncatedSVD(64, random_state=42).fit_transform(tf), dtype=torch.float)
    )
    quant = Quantizer()
    opt = torch.optim.Adam(quant.parameters(), lr=0.005)
    for _ in range(80):
        codes, error, penalty = quant(x)
        opt.zero_grad()
        (error + penalty).backward()
        opt.step()
    codes, error, _ = quant(x)
    pairs = torch.tensor(
        [(idx[a], idx[b]) for h in histories.values() for a, b in zip(h, h[1:], strict=False)]
    )
    model = Generator()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(30):
        a, b = codes[pairs[:, 0]], codes[pairs[:, 1]]
        logits = model(a, b)
        loss = F.cross_entropy(logits.reshape(-1, 32), b.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    resolved = {}
    preds = {}
    with torch.no_grad():
        unique, inv = codes.unique(dim=0, return_inverse=True)
        cache = {}
        for u in targets:
            last = idx[histories[u][-1]]
            if last not in cache:
                pred = model(codes[last].expand(len(unique), -1), unique).log_softmax(-1)
                cache[last] = pred.gather(2, unique.unsqueeze(-1)).sum(1).flatten()[inv]
            order = cache[last].argsort(descending=True, stable=True).tolist()
            similarity = (x @ x[last]).tolist()
            logits = cache[last].tolist()
            chosen = sorted(order, key=lambda i: (-logits[i], -similarity[i]))
            resolved[u] = [keys[i] for i in chosen if keys[i] not in histories[u]][:10]
            preds[u] = [keys[i] for i in order if keys[i] not in histories[u]][:10]
    result = dict(
        score=score(preds, targets),
        resolved=score(resolved, targets),
        reconstruction=float(error.detach()),
        unique_codes=len(unique),
        collision_fraction=1 - len(unique) / len(keys),
        utilization=[len(c.unique()) / 32 for c in codes.T],
        invalid_constrained=sum(i not in idx for ids in preds.values() for i in ids),
    )
    torch.save(
        dict(keys=keys, codes=codes, generator=model.state_dict(), quantizer=quant.state_dict()),
        "data/processed/v4/generator.pt" if v4 else "data/processed/semantic.pt",
    )
    print(result)
    Path(
        "data/processed/v4/generative.json" if v4 else "data/processed/generative.json"
    ).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
