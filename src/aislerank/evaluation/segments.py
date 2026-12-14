"""Time-disjoint next-item evaluation with frozen train, development and test cutoffs."""

import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
from itertools import chain, islice
from math import log2
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np

from aislerank.data.index import populate_neighbors
from aislerank.ranking.catalog_rank import bootstrap
from aislerank.recommendation.segments import candidates
from aislerank.retrieval.catalog_vectors import Channel
from aislerank.retrieval.indexed import Indexed

ROOT = Path("data/processed/v4")


def run():
    idx = Indexed(ROOT / "catalog-v2.db")
    channel = Channel(
        ROOT.parent / "vectors", Path("data/raw/bge-small-en-v1.5"), idx.catalog_id, idx.count
    )
    with idx.connect() as db:
        rows = dict(db.execute("select id,parent from docs order by id"))
    ids = {p: i for i, p in reversed(rows.items())}

    @lru_cache(80000)
    def similar(seed):
        return [rows[i] for i, _ in channel.neighbors(ids[seed], 20)]

    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db:
        db.read_parquet(str(ROOT / "reviews.parquet")).create_view("raw")
        db.execute("create table catalog as select unnest(?) item", [list(ids)])
        db.execute("""create table actions as select user_id,item,min(ts) t from raw semi join catalog using(item)
            where rating>=4 and user_id is not null group by 1,2""")
        cuts = db.execute("select quantile_disc(t,[.7,.8,.9,1.0]) from actions").fetchone()[0]
        cuts[-1] += 1
        report = {"catalog": idx.catalog_id, "cuts": cuts}
        model = None
        for phase, start, end in zip(("train", "dev", "test"), cuts[:-1], cuts[1:], strict=True):
            db.execute(
                "create or replace temp table logs as select user_id,item,t ts,5 rating from actions where t<?",
                [start],
            )
            for table in ("positive", "counts"):
                db.execute(f"drop table if exists {table}")
            edges = defaultdict(list)
            with closing(sqlite3.connect(":memory:")) as graph:
                graph.execute("create table neighbors(seed,item,weight)")
                populate_neighbors(graph, db)
                for a, b, w in graph.execute("select * from neighbors"):
                    edges[a].append((b, w))
            popular = dict(
                db.execute(
                    "select item,count(*) n from logs group by item order by n desc,item"
                ).fetchall()
            )
            users = db.execute(
                """select list(item order by t desc,item) filter(t<?) history,
                first(item order by t,item) filter(t>=?) target from actions where t<?
                group by user_id having min(t)<? and max(t)>=? order by md5(user_id) limit 15000""",
                [start, start, end, start, start],
            ).fetchall()
            samples = []
            labels = []
            stats = []
            coverage = set()
            for history, target in users:
                history = history[:20]
                keys, x, graph_scores = candidates(
                    history, lambda seed, edges=edges: edges.get(seed, ()), similar, popular
                )
                if phase == "train":
                    if target in keys:
                        samples.extend(x)
                        labels.extend(k == target for k in keys)
                    continue
                seen = set(history)
                ordered = sorted(graph_scores, key=lambda i: (-graph_scores[i], i))
                base = list(
                    islice(
                        (
                            i
                            for i in chain(ordered, (i for i in popular if i not in graph_scores))
                            if i not in seen
                        ),
                        50,
                    )
                )
                scores = model.predict(np.asarray(x), num_threads=1)
                ranked = [keys[i] for i in np.argsort(-scores, kind="stable")[:50]]
                coverage.update(ranked[:10])

                def metrics(seq, target=target):
                    pos = seq.index(target) + 1 if target in seq else 51
                    return [pos <= 10, pos <= 50, 1 / log2(pos + 1) if pos <= 10 else 0]

                stats.append([len(history), *metrics(base), *metrics(ranked)])
            if phase == "train":
                x = np.asarray(samples, dtype="float32")
                model = lgb.train(
                    dict(
                        objective="binary",
                        num_leaves=12,
                        min_data_in_leaf=100,
                        num_threads=4,
                        learning_rate=0.06,
                        seed=42,
                        verbosity=-1,
                    ),
                    lgb.Dataset(x, label=np.asarray(labels, dtype=int)),
                    num_boost_round=75,
                )
                model.save_model(str(ROOT / "segment-model.txt"))
                report["train"] = dict(
                    users=len(users), positive_groups=sum(labels), pairs=len(labels)
                )
                del x, samples, labels
            else:
                data = np.asarray(stats)
                result = {"coverage10": len(coverage) / idx.count}
                for name, mask in [
                    ("all", data[:, 0] > 0),
                    ("single", data[:, 0] == 1),
                    ("short", (data[:, 0] >= 2) & (data[:, 0] < 6)),
                    ("long", data[:, 0] >= 6),
                ]:
                    part = data[mask]
                    if len(part):
                        result[name] = dict(
                            users=len(part),
                            base=part[:, 1:4].mean(0).tolist(),
                            candidate=part[:, 4:].mean(0).tolist(),
                            hit_delta_ci95=bootstrap(part[:, 4] - part[:, 1]),
                        )
                report[phase] = result
            print(phase, report[phase], flush=True)
        popular = dict(
            db.execute(
                "select item,count(*) n from actions group by item order by n desc,item"
            ).fetchall()
        )
        (ROOT / "segment-popular.json").write_text(
            json.dumps(dict(catalog=idx.catalog_id, counts=popular))
        )
        (ROOT / "segments.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
