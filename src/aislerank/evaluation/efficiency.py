"""Compare fp32, int8 and fp16 storage on identical title and query embeddings."""

import json
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import torch

from aislerank.data.catalog import load_catalog
from aislerank.ranking.encoders import Towers, encode


def run():
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(2)
    model = Towers()
    model.load_state_dict(torch.load("data/processed/esci/towers.pt", weights_only=True))
    products = [
        p
        for path in sorted(Path("data/processed/search_sample").glob("meta_*.jsonl"))
        for p in load_catalog(path)
    ]
    tokens = torch.tensor([encode(p.title, 20) for p in products])
    with torch.no_grad():
        docs = model.encode(tokens, model.item).numpy()
        queries = model.encode(tokens[::15, :8], model.query).numpy()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = model.encode(tokens, model.item).float().numpy()
    result = {}
    for name, source, idx in [
        ("float32", docs, faiss.IndexFlatIP(64)),
        ("mixed_bf16", mixed, faiss.IndexFlatIP(64)),
        (
            "float16",
            docs,
            faiss.IndexScalarQuantizer(
                64, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT
            ),
        ),
        (
            "int8",
            docs,
            faiss.IndexScalarQuantizer(
                64, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
            ),
        ),
    ]:
        idx.train(source)
        idx.add(source)
        start = perf_counter()
        _, ids = idx.search(queries, 10)
        ms = (perf_counter() - start) * 1000
        if name == "float32":
            ref = ids
        result[name] = dict(
            bytes=int(faiss.serialize_index(idx).size),
            ms=ms,
            overlap10=float(
                np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, ref, strict=True)])
            ),
        )
    print(result)
    Path("data/processed/efficiency.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
