"""Catalog-wide sparse expansion and token-level late interaction."""

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional as F

from aislerank.data.vector_build import checksum
from aislerank.evaluation.matching import Matcher
from aislerank.ranking.encoders import encode


def tokens(texts, length):
    x = torch.tensor([encode(t, length) for t in texts])
    return torch.where(x == 0, 0, x % 511 + 1)


def train(db, path):
    torch.manual_seed(42)
    titles = [x[0] for x in db.execute("select title from docs order by id limit 24000")]
    d = tokens(titles, 20)
    # Predict the matching title from a randomly sampled short phrase.
    offsets = (torch.rand(len(d)) * ((d > 0).sum(1) - 2).clamp(min=1)).long()
    q = d.gather(1, offsets[:, None] + torch.arange(3))
    models = {}
    for kind in ("sparse", "late"):
        model = Matcher(kind)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        for batch in torch.randperm(len(d)).split(128):
            query = q[batch]
            docs = d[batch]
            a, b = model.vector(query), model.vector(docs)
            if kind == "late":
                m = torch.einsum("bqe,nde->bnqd", a, b)
                logits = m.masked_fill(docs[None, :, None, :] == 0, -2).amax(-1).sum(-1) * 6
            else:
                logits = F.normalize(a) @ F.normalize(b).T * 14
            loss = F.cross_entropy(logits, torch.arange(len(batch)))
            opt.zero_grad()
            loss.backward()
            opt.step()
        models[kind] = model.state_dict()
    temp = path.with_suffix(".tmp")
    torch.save(models, temp)
    temp.replace(path)


def load(path):
    models = {}
    for name, state in torch.load(path, map_location="cpu", weights_only=True).items():
        model = Matcher(name)
        model.load_state_dict(state)
        models[name] = model.eval()
    return models


@torch.inference_mode()
def encode_rows(models, rows):
    ids = tokens(rows, 20)
    weights, terms = models["sparse"].vector(ids).topk(20)
    vectors = (models["late"].vector(ids) * 127).round().to(torch.int8)
    return dict(
        terms=terms.numpy().astype("int16"),
        weights=weights.numpy(),
        tokens=ids.numpy().astype("int16"),
        vectors=vectors.numpy(),
    )


def build(index, root):
    torch.set_num_threads(1 if sys.platform == "darwin" and "faiss" in sys.modules else 4)
    root.mkdir(exist_ok=True, parents=True)
    path = root / "weights.pt"
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        _, catalog, count = db.execute("select * from manifest").fetchone()
        if not path.exists():
            train(db, path)
        models = load(path)
        digest = checksum(path)
        folder = root / "blocks"
        folder.mkdir(exist_ok=True)
        blocks = []
        cursor = db.execute("select id,source,line,title from docs order by id")
        while rows := cursor.fetchmany(4096):
            key = hashlib.sha256((digest + json.dumps(rows)).encode()).hexdigest()
            out = folder / (key + ".npz")
            if not out.exists():
                data = [
                    encode_rows(models, [r[3] for r in rows[j : j + 256]])
                    for j in range(0, len(rows), 256)
                ]
                temp = folder / (uuid4().hex + ".npz")
                np.savez(temp, **{k: np.concatenate([v[k] for v in data]) for k in data[0]})
                temp.replace(out)
            blocks.append((out.name, checksum(out)))
            if len(blocks) % 10 == 0:
                print("indexed", rows[-1][0], flush=True)
        if not blocks or db.execute("select count(*) from docs").fetchone()[0] != count:
            raise ValueError("Incomplete index")
        tmp = root / (uuid4().hex + ".tmp")
        tmp.write_text(
            json.dumps(dict(catalog=catalog, count=count, weights=digest, blocks=blocks))
        )
        tmp.replace(root / (catalog + ".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("root", type=Path)
    build(**vars(parser.parse_args()))


def top(scores, k):
    ids = np.flatnonzero(scores > 0)
    if len(ids) > k:
        ids = ids[np.argpartition(-scores[ids], k - 1)[:k]]
    return ids[np.lexsort((ids, -scores[ids]))]


class Matching:
    def __init__(self, root, index, modes):
        path = root / (index.catalog_id + ".json")
        self.version = checksum(path)[:12]
        meta = json.loads(path.read_text())
        if (meta["count"], meta["catalog"], meta["weights"]) != (
            index.count,
            index.catalog_id,
            checksum(root / "weights.pt"),
        ):
            raise ValueError("Matching snapshot mismatch")
        if sys.platform == "darwin" and "faiss" in sys.modules:
            torch.set_num_threads(1)
        self.modes = modes
        self.models = load(root / "weights.pt")
        self.vectors = np.empty((index.count, 20, 24), np.int8)
        sparse_rows = []
        postings = []
        centers = np.zeros((512, 24), np.float32)
        offset = 0
        for name, digest in meta["blocks"]:
            block = root / "blocks" / name
            if checksum(block) != digest:
                raise ValueError("Matching block checksum mismatch")
            with np.load(block) as data:
                ids = data["tokens"]
                v = data["vectors"]
                n = len(ids)
                self.vectors[offset : offset + n] = v
                offset += n
                ptr = np.arange(n + 1) * 20
                sparse_rows.append(
                    sparse.csr_matrix(
                        (data["weights"].ravel(), data["terms"].ravel(), ptr), shape=(n, 512)
                    )
                )
                terms = sparse.csr_matrix(
                    ((ids > 0).ravel().astype("f"), ids.ravel(), ptr), shape=(n, 512)
                )
                terms.eliminate_zeros()
                postings.append(terms)
                centers += sparse.csr_matrix(
                    (np.ones(ids.size, "f"), (ids.ravel(), np.arange(ids.size))),
                    shape=(512, ids.size),
                ) @ v.reshape(-1, 24)
        if offset != index.count:
            raise ValueError("Incomplete blocks")
        self.expansion = sparse.vstack(sparse_rows).T.tocsr()
        self.postings = sparse.vstack(postings).T.tocsr()
        self.centers = centers / np.maximum(1, np.linalg.norm(centers, axis=1, keepdims=True))

    @torch.inference_mode()
    def search(self, query):
        q = tokens([query], 8)
        results = {}
        if "splade" in self.modes:
            vector = self.models["sparse"].vector(q)[0].numpy()
            ids = top(vector, 20)
            scores = self.expansion[ids].T @ vector[ids]
            results["splade"] = {int(i) + 1: float(scores[i]) for i in top(scores, 300)}
        if "colbert" in self.modes:
            words = self.models["late"].vector(q)[0][q[0] != 0].numpy()
            # Shortlist from token centroids, then compute masked MaxSim.
            weights = (words @ self.centers.T).max(0)
            ids = top(weights, len(words) * 3)
            scores = self.postings[ids].T @ (
                weights[ids] / np.maximum(1, np.diff(self.postings.indptr)[ids]) ** 0.5
            )
            candidates = top(scores, 1200)
            docs = self.vectors[candidates].astype("f") / 127
            sim = docs @ words.T
            sim[~docs.any(-1)] = -2
            values = sim.max(1).sum(1)
            results["colbert"] = {
                int(candidates[i]) + 1: float(values[i]) for i in top(values, 300)
            }
        return results
