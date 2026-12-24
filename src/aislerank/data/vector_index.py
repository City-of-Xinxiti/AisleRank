"""Validate vector shards and select IVF probes against exact inner products."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import faiss
import numpy as np

from aislerank.data.vector_build import checksum, fingerprint
from aislerank.evaluation.catalog_live import QUERIES
from aislerank.retrieval.multilingual import Multilingual
from aislerank.retrieval.query import parse

PREFIX = "Represent this sentence for searching relevant passages: "


def build(path, base, folder):
    faiss.omp_set_num_threads(1 if sys.platform == "darwin" else 6)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        _, catalog, count = db.execute("select * from manifest").fetchone()
        sample = db.execute(
            "select id,title from docs where (id%2503=1 or id=1) order by id"
        ).fetchall()
    root = base / catalog / folder.name
    meta = json.loads((root / "manifest.json").read_text())
    if meta["catalog"] != catalog or meta["encoder"] != fingerprint(folder):
        raise ValueError("Snapshot mismatch")
    matrix = np.vstack([np.load(root / f) for f in meta["shards"]])
    if matrix.shape != (count, 384) or not np.allclose(
        np.linalg.norm(matrix, axis=1), 1, atol=1e-4
    ):
        raise ValueError("Incomplete or invalid embeddings")
    model = Multilingual(folder)
    ref = model.encode([t for _, t in sample])
    similarities = (matrix[[i - 1 for i, _ in sample]] * ref).sum(1)
    queries = [PREFIX + parse(q).query if model.cls else q for q in QUERIES]
    vectors = np.vstack([model.encode([q]) for q in queries])
    exact = faiss.IndexFlatIP(384)
    exact.add(matrix)
    truth = exact.search(vectors, 100)[1]
    approx = faiss.IndexIVFFlat(
        faiss.IndexFlatIP(384), 384, min(512, max(1, count // 40)), faiss.METRIC_INNER_PRODUCT
    )
    approx.train(matrix[np.random.default_rng(42).choice(count, min(count, 60000), replace=False)])
    approx.add(matrix)
    trials = {}
    for n in (16, 32, 64, 128, 256, 512):
        n = min(n, approx.nlist)
        approx.nprobe = n
        ids = approx.search(vectors, 100)[1]
        trials[n] = float(
            np.mean(
                [
                    len((set(a) & set(b)) - {-1}) / min(100, count)
                    for a, b in zip(truth, ids, strict=True)
                ]
            )
        )
        if trials[n] >= 0.98:
            break
    stats = dict(
        catalog=catalog,
        count=count,
        encoder=meta["encoder"],
        cosine_mean=float(similarities.mean()),
        cosine_min=float(similarities.min()),
        probe_recall=trials,
        nprobe=approx.nprobe,
        queries=len(queries),
    )
    print(stats, flush=True)
    if similarities.mean() < 0.95 or trials[approx.nprobe] < 0.98:
        raise ValueError("Encoder or retrieval validation failed")
    faiss.write_index(approx, str(root / "ivf.tmp"))
    (root / "ivf.tmp").replace(root / "ivf.faiss")
    stats["sha256"] = checksum(root / "ivf.faiss")
    temp = root / "validation.tmp"
    temp.write_text(json.dumps(stats, indent=2))
    temp.replace(root / "validation.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    for folder in args.folders:
        build(args.index, args.out, folder)
