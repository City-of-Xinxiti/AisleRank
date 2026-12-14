"""Build title TF-IDF and supervised two-tower indexes for the same row IDs."""

import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from aislerank.data.vector_build import checksum
from aislerank.ranking.encoders import Towers, encode
from aislerank.retrieval.indexed import Indexed


def digests(folder):
    return {
        name: checksum(folder / name)
        for name in ("tf.npz", "idf.npy", "vocabulary.json", "tower.faiss")
    }


def towers(path):
    model = Towers()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def build(index, root, path):
    db = Indexed(index)
    folder = root / db.catalog_id
    folder.mkdir(exist_ok=True, parents=True)
    with db.connect() as conn:
        titles = [r[0] for r in conn.execute("select title from docs order by id")]
    tf = TfidfVectorizer(dtype=np.float32, min_df=2, sublinear_tf=True, strip_accents="unicode")
    matrix = tf.fit_transform(titles)
    sparse.save_npz(folder / "tf.npz", matrix.T.tocsr())
    np.save(folder / "idf.npy", tf.idf_)
    (folder / "vocabulary.json").write_text(
        json.dumps({k: int(v) for k, v in tf.vocabulary_.items()})
    )
    torch.set_num_threads(4)
    model = towers(path)
    idx = faiss.IndexFlatIP(64)
    with torch.inference_mode():
        for i in range(0, len(titles), 2048):
            tokens = torch.tensor([encode(t, 20) for t in titles[i : i + 2048]])
            idx.add(model.encode(tokens, model.item).numpy())
    faiss.write_index(idx, str(folder / "tower.faiss"))
    report = dict(
        count=idx.ntotal,
        sha256=digests(folder),
        catalog=db.catalog_id,
        terms=len(tf.vocabulary_),
        tower=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (folder / "title.json").write_text(json.dumps(report, indent=2))
    print(report)


class Titles:
    def __init__(self, index, root, path):
        folder = root / index.catalog_id
        meta = json.loads((folder / "title.json").read_text())
        if (
            meta["catalog"] != index.catalog_id
            or meta["sha256"] != digests(folder)
            or meta["tower"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError("Title model mismatch")
        self.model = towers(path)
        self.index = faiss.read_index(str(folder / "tower.faiss"))
        self.matrix = sparse.load_npz(folder / "tf.npz")
        self.tf = TfidfVectorizer(
            dtype=np.float32,
            sublinear_tf=True,
            strip_accents="unicode",
            vocabulary=json.loads((folder / "vocabulary.json").read_text()),
        )
        self.tf.idf_ = np.load(folder / "idf.npy")
        if self.index.ntotal != index.count or self.matrix.shape != (meta["terms"], index.count):
            raise ValueError("Title index mismatch")

    @torch.inference_mode()
    def lookup(self, q):
        scores = (self.tf.transform([q]) @ self.matrix).tocsr()
        order = np.lexsort((scores.indices, -scores.data))[:300]
        sparse_hits = {int(scores.indices[i]) + 1: float(scores.data[i]) for i in order}
        if getattr(self, "remote", None):
            vector = self.remote.infer("rank_query", q=np.asarray([encode(q, 8)]))
        else:
            vector = self.model.encode(torch.tensor([encode(q, 8)]), self.model.query).numpy()
        vals, ids = self.index.search(vector, 300)
        return sparse_hits, {
            int(i) + 1: float(s) for i, s in zip(ids[0], vals[0], strict=True) if i >= 0 and s > 0
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("index", "root", "path"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
