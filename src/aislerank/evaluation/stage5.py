"""Train constrained semantic recall and export a CPU lookup for Rank."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from aislerank.evaluation.recommend import score, split
from aislerank.recommendation.policy import explore, identity
from aislerank.recommendation.recommender import Recommender


def semantic(products, histories, targets, folder):
    import torch
    from torch.nn import functional as F

    from aislerank.evaluation.generative import Generator, Quantizer

    torch.set_num_threads(4)
    torch.manual_seed(42)
    titles = {p.product_id: p.title for p in products}
    keys = list(titles)
    index = {k: i for i, k in enumerate(keys)}
    tf = TfidfVectorizer(stop_words="english").fit_transform(titles.values())
    x = F.normalize(
        torch.tensor(TruncatedSVD(64, random_state=42).fit_transform(tf), dtype=torch.float32)
    )
    quant = Quantizer()
    opt = torch.optim.Adam(quant.parameters(), lr=0.005)
    for _ in range(80):
        _, error, penalty = quant(x)
        opt.zero_grad()
        (error + penalty).backward()
        opt.step()
    codes = quant(x)[0].detach()
    pairs = torch.tensor(
        [(index[a], index[b]) for h in histories.values() for a, b in zip(h, h[1:], strict=False)]
    )
    model = Generator()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(30):
        a, b = codes[pairs[:, 0]], codes[pairs[:, 1]]
        opt.zero_grad()
        F.cross_entropy(model(a, b).reshape(-1, 32), b.flatten()).backward()
        opt.step()
    model.eval()
    # Decode only catalog codes. Cache probabilities per distinct source code.
    unique, inv = codes.unique(dim=0, return_inverse=True)
    ranked = {}
    start = time.perf_counter()
    with torch.inference_mode():
        for i, code in enumerate(unique):
            logits = model(code.expand(len(unique), -1), unique).log_softmax(-1)
            ranked[i] = logits.gather(2, unique.unsqueeze(-1)).sum(1).flatten()[inv].numpy()
    neighbors = {}
    vectors = x.numpy()
    for i, k in enumerate(keys):
        sim = vectors @ vectors[i]
        order = np.lexsort((-sim, -ranked[int(inv[i])]))
        neighbors[k] = [keys[j] for j in order[:41] if i != j][:40]
    output = dict(
        catalog=identity(products),
        created=int(time.time()),
        source="review_history",
        neighbors=neighbors,
    )
    (folder / "semantic.json").write_text(json.dumps(output))
    torch.save(
        dict(generator=model.state_dict(), quantizer=quant.state_dict(), codes=codes, keys=keys),
        folder / "semantic.pt",
    )
    report = {"codes": len(unique), "build_seconds": time.perf_counter() - start}
    from aislerank.retrieval.hybrid import BM25

    bm = BM25()
    bm.fit(products)
    base = Recommender(
        products, ({"user_id": u, "product_id": p} for u, h in histories.items() for p in h)
    )
    for name in ("semantic", "vector", "bm25", "fusion"):
        preds = {}
        start = time.perf_counter()
        for u in targets:
            seed = histories[u][-1]
            if name == "fusion":
                scores = {pid: 1 / (10 + i) for i, pid in enumerate(base.recommend(u, 40))}
                for prev in reversed(histories[u][-3:]):
                    for i, pid in enumerate(neighbors[prev][:20]):
                        scores[pid] = scores.get(pid, 0) + 0.55 / (10 + i)
                pool = sorted(scores, key=lambda pid: -scores[pid])
            elif name == "semantic":
                pool = neighbors[seed]
            elif name == "vector":
                pool = [keys[i] for i in np.argsort(-(vectors @ vectors[index[seed]]))]
            else:
                pool = [p.product_id for p in bm.search(titles[seed], 100)]
            preds[u] = list(dict.fromkeys(k for k in pool if k not in histories[u]))[:10]
        report[name] = dict(
            **score(preds, targets),
            ms=(time.perf_counter() - start) * 1000 / len(targets),
            invalid=sum(i not in index for ids in preds.values() for i in ids),
            duplicates=sum(len(ids) - len(set(ids)) for ids in preds.values()),
        )
    return report


def replay(root, folder):
    folder.mkdir(exist_ok=True, parents=True)
    products, train, histories, targets, cutoff = split(root)
    model = Recommender(products, train)
    report = dict(catalog=identity(products), cutoff=cutoff)
    for policy in ("off", "ucb", "thompson"):
        preds = {}
        stats = {}
        for user in targets:
            candidates = [model.catalog[p] for p in model.recommend(user, 40)]
            selected = explore(candidates, 10, stats, policy, user)
            preds[user] = [p.product_id for p in selected]
            for pid in preds[user]:
                n, c = stats.get(pid, (0, 0))
                stats[pid] = (n + 1, c + int(pid == targets[user]))
        report[policy] = dict(**score(preds, targets), coverage=len(stats) / len(model.ids))
    report.update(semantic(products, histories, targets, folder))
    (folder / "recall.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/processed/search_sample"))
    parser.add_argument("--folder", type=Path, default=Path("data/processed/stage5"))
    replay(**vars(parser.parse_args()))
