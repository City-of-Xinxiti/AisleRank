"""Check deployed IVF files on held-out English queries and normalized Chinese intents."""

import json
from pathlib import Path

import duckdb
import faiss
import numpy as np

from aislerank.evaluation.catalog_compare import read
from aislerank.evaluation.catalog_live import QUERIES
from aislerank.retrieval.catalog_vectors import PREFIX, probe_count
from aislerank.retrieval.multilingual import Multilingual
from aislerank.retrieval.query import parse


def run():
    root = Path("data/processed/v4")
    folder = root / "comparison"
    catalog = json.loads((folder / "comparison.json").read_text())["base"]["catalog"]
    reserved = {parse(q).query for q in QUERIES}
    chinese = {}
    for r in read(folder / "runs.jsonl"):
        key = parse(r["q"]).query
        if key not in reserved:
            chinese.setdefault(key, r["q"])
    english = [
        r[0]
        for r in duckdb.sql(
            "select distinct q from 'data/processed/esci/features.parquet' where part='test' order by q"
        ).fetchall()
    ]
    extra = [
        r[0]
        for r in duckdb.sql("""select lower(trim(query)) q from 'data/raw/esci/examples.parquet'
      where product_locale='us' and split='test' and lower(trim(query)) not in
      (select q from 'data/processed/esci/features.parquet') group by 1 order by md5(lower(trim(query))) limit 200""").fetchall()
    ]
    results = {}
    faiss.omp_set_num_threads(4)
    for name in ("bge-small-en-v1.5", "multilingual"):
        path = root.parent / "vectors" / catalog / name
        meta = json.loads((path / "manifest.json").read_text())
        encoder = Multilingual(Path("data/raw") / name)
        exact = faiss.IndexFlatIP(384)
        for file in meta["shards"]:
            exact.add(np.load(path / file))
        ivf = faiss.read_index(str(path / "ivf.faiss"))
        for label, qs in (
            ("zh", list(chinese) if encoder.cls else list(chinese.values())),
            ("en", english),
            ("extra", extra),
        ):
            vectors = np.vstack([encoder.encode([(PREFIX if encoder.cls else "") + q]) for q in qs])
            truth = exact.search(vectors, 100)[1]
            approx = ivf.search(vectors, 100)[1]
            overlap = [len(set(a) & set(b)) / 100 for a, b in zip(truth, approx, strict=True)]
            deep = np.empty_like(approx)
            probes = np.array([probe_count(q, ivf.nprobe) for q in qs])
            for n in np.unique(probes):
                deep[probes == n] = ivf.search(
                    vectors[probes == n], 100, params=faiss.SearchParametersIVF(nprobe=int(n))
                )[1]
            improved = [len(set(a) & set(b)) / 100 for a, b in zip(truth, deep, strict=True)]
            results[f"{name}_{label}"] = dict(
                nprobe=ivf.nprobe,
                queries=len(qs),
                recall100=float(np.mean(overlap)),
                deep_recall100=float(np.mean(improved)),
                minimum=min(improved),
            )
    print(results)
    (root / "vector-holdout.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
