"""Time-split recommendation, multi-interest retrieval and sampled graph encoders."""

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F

ROOT = Path("data/processed/v4")


def dataset():
    db = duckdb.connect(config={"threads": 4, "memory_limit": "4GB"})
    db.execute("""create temp table reviews as select user_id,item,min(ts) t
    from 'data/processed/v4/reviews.parquet' where rating>=4 and user_id is not null and item is not null group by 1,2""")
    cutoff = db.execute("select quantile_disc(t,0.8) from reviews").fetchone()[0]
    db.execute(
        """create temp table ids as select item,row_number() over(order by n desc,item) id,n from
    (select item,count(*) n from reviews where t<? group by item order by n desc,item limit 12000)""",
        [cutoff],
    )
    rows = db.execute(
        """select user_id,list(id order by t,id) filter(t<?) h,
    first(id order by t,id) filter(t>=?) y from reviews join ids using(item)
    group by user_id having count(*)>1 and count(*) filter(t<?)>0 order by user_id""",
        [cutoff, cutoff, cutoff],
    ).fetchall()
    keys = db.execute("select item,n from ids order by id").fetchall()
    print(cutoff, len(rows), len(keys), flush=True)
    return rows, keys, cutoff


def graph(histories, n):
    lengths = [len(h) for h in histories]
    h = sparse.csr_matrix(
        (np.ones(sum(lengths), np.float32), np.concatenate(histories), np.cumsum([0] + lengths)),
        shape=(len(lengths), n),
    )
    edges = (h.T @ h).tocsr()
    edges.setdiag(0)
    edges.eliminate_zeros()
    transition = sparse.diags(1 / np.maximum(edges.sum(1).A1, 1)) @ edges

    def top(matrix):
        result = np.zeros((n, 12), dtype="int64")
        weight = np.zeros_like(result, dtype="float32")
        for i in range(n):
            row = matrix.getrow(i)
            ix = np.argsort(-row.data)[:12]
            result[i, : len(ix)] = row.indices[ix]
            weight[i, : len(ix)] = row.data[ix]
        return result, weight

    ids, w = top(transition)
    sampled = sparse.csr_matrix(
        (w.flatten(), (np.arange(n).repeat(12), ids.flatten())), shape=(n, n)
    )
    walk = sampled + sampled @ sampled
    walk.setdiag(0)
    walk.eliminate_zeros()
    return edges, {"sage": (ids, (w > 0).astype("float32")), "pin": top(walk)}


class Interest(nn.Module):
    def __init__(self, n, mode, device, neighbors):
        super().__init__()
        self.mode = mode
        self.embed = nn.Embedding(n, 32, padding_idx=0)
        self.head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))
        self.attn = nn.Linear(32, 4)
        self.combine = nn.Linear(64, 32)
        self.register_buffer("planes", torch.randn(32, 16))
        if mode in neighbors:
            ids, w = neighbors[mode]
            self.register_buffer("ids", torch.tensor(ids, device=device))
            self.register_buffer("weights", F.normalize(torch.tensor(w, device=device), p=1))

    def table(self):
        x = self.embed.weight
        if self.mode in ("sage", "pin"):
            adj = (x[self.ids] * self.weights[:, :, None]).sum(1)
            x = F.normalize(self.combine(torch.cat([x, adj], 1)))
        return x

    def forward(self, h, items):
        table = self.table()
        mask = h.ne(0)
        x = table[h] * mask[:, :, None]
        v = table[items]
        if self.mode in ("comirec", "mind"):
            route = self.attn(x).transpose(1, 2)
            if self.mode == "mind":
                for _ in range(3):
                    pooled = route.softmax(1) @ x
                    length = pooled.square().sum(2, keepdim=True)
                    z = F.normalize(pooled, dim=2) * length / (1 + length)
                    route = route + z @ x.transpose(1, 2)
            else:
                z = route.masked_fill(~mask[:, None], -torch.inf).softmax(2) @ x
            return (self.head(z) @ v.transpose(1, 2)).amax(1)
        if self.mode in ("sim", "eta", "sdim", "din"):
            dot = v @ x.transpose(1, 2)
            if self.mode == "sim":
                selected = dot
            else:
                selected = (v @ self.planes).sign() @ (x @ self.planes).sign().transpose(1, 2)
            if self.mode == "sdim":
                weights = F.normalize(((selected >= 6) & mask[:, None]).float(), p=1, dim=2)
            else:
                if self.mode != "din":
                    ix = selected.masked_fill(~mask[:, None], -torch.inf).topk(4).indices
                    dot = torch.full_like(dot, -torch.inf).scatter(2, ix, dot.gather(2, ix))
                weights = dot.masked_fill(~mask[:, None], -torch.inf).softmax(2)
            return ((weights @ x) * v).sum(2) / 6
        pooled = self.head(x.sum(1) / mask.sum(1, keepdim=True))
        return (pooled[:, None] * v).sum(2)


def run():
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, keys, cutoff = dataset()
    n = len(keys) + 1
    histories = [h for _, h, _ in rows if len(h) > 1]
    edges, neighbors = graph(histories, n)
    examples = [(h[:j], h[j]) for h in histories for j in range(max(1, len(h) - 3), len(h))]
    rng = np.random.default_rng(42)
    rng.shuffle(examples)
    examples = examples[:30000]
    holdout = [(h, y) for _, h, y in rows if y]
    rng.shuffle(holdout)
    test = holdout[:1024]

    def pack(pairs):
        return torch.tensor(
            [[0] * max(0, 32 - len(h)) + h[-32:] for h, _ in pairs], device=device
        ), torch.tensor([y for _, y in pairs], device=device)

    h, y = pack(examples)
    t, truth = pack(test)
    result = dict(
        device=device,
        cutoff=cutoff,
        items=n - 1,
        pairs=len(examples),
        eligible=len(holdout),
        test=len(test),
        max_history=max(len(a) for a, _ in test),
    )

    def measure(name, scores):
        for row, (hist, _) in zip(scores, test, strict=True):
            row[hist] = -torch.inf
        scores[:, 0] = -torch.inf
        ids = scores.topk(50).indices
        hit = ids == truth[:, None]
        lengths = np.array([len(a) for a, _ in test])
        gains = (
            (hit[:, :10].float() / torch.arange(2, 12, device=device).log2()).sum(1).cpu().numpy()
        )
        result[name] = dict(
            hit10=hit[:, :10].any(1).float().mean().item(),
            recall50=hit.any(1).float().mean().item(),
            ndcg10=float(gains.mean()),
            coverage50=ids.unique().numel() / (n - 1),
        )
        for key, mask in [
            ("single", lengths == 1),
            ("multiple", lengths > 1),
            ("long", lengths > 10),
        ]:
            if mask.any():
                result[name][key] = [int(mask.sum()), float(gains[mask].mean())]
        print(name, result[name], flush=True)
        (ROOT / "interests.json").write_text(json.dumps(result, indent=2))

    popularity = np.array([0] + [v for _, v in keys])
    norm = sparse.diags(1 / np.sqrt(popularity.clip(min=1)))
    similarity = (norm @ edges @ norm).tocsr()
    measure(
        "itemcf", torch.tensor(np.vstack([similarity[a].sum(0).A1 for a, _ in test]), device=device)
    )
    for mode in ("youtube", "mind", "comirec", "din", "sim", "eta", "sdim", "sage", "pin"):
        torch.manual_seed(42)
        m = Interest(n, mode, device, neighbors).to(device)
        optimizer = torch.optim.AdamW(m.parameters(), lr=0.003)
        for b in torch.randperm(len(y), device=device).split(512):
            items = torch.cat([y[b, None], torch.randint(1, n, (len(b), 63), device=device)], 1)
            logits = m(h[b], items)
            logits = logits.masked_fill(
                (items == y[b, None]) & (torch.arange(items.size(1), device=device) > 0), -1e5
            )
            loss = F.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long, device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            start = time.perf_counter()
            scores = torch.cat(
                [
                    torch.cat(
                        [
                            m(batch, c.expand(len(batch), -1))
                            for c in torch.arange(n, device=device).split(512)
                        ],
                        1,
                    )
                    for batch in t.split(64)
                ]
            )
            if device == "cuda":
                torch.cuda.synchronize()
            result[mode + "_seconds"] = time.perf_counter() - start
            measure(mode, scores)
            torch.save(dict(model=m.state_dict(), keys=keys), ROOT / (mode + ".pt"))


if __name__ == "__main__":
    run()
