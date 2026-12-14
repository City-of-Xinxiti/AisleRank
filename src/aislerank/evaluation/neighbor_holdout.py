"""Next distinct parent over the indexed universe with a train-only neighbor graph."""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import chain, islice
from math import log2
from pathlib import Path

import duckdb
import numpy as np

from aislerank.data.index import populate_neighbors
from aislerank.ranking.catalog_rank import bootstrap
from aislerank.recommendation import trending


def measure(index, reviews, vectors=None):
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as snapshot:
        category = dict(snapshot.execute("select parent,source from docs order by id desc"))
        parents = list(category)
    with (
        duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as db,
        closing(sqlite3.connect(":memory:")) as graph,
    ):
        db.read_parquet(str(reviews)).create_view("raw")
        db.execute("create table catalog as select unnest(?) item", [parents])
        db.execute("""create temp table actions as select user_id,item,min(ts) t from raw
            semi join catalog using(item) where rating>=4 and user_id is not null group by 1,2""")
        cutoff = db.execute("select quantile_disc(t,.8) from actions").fetchone()[0]
        db.execute(
            "create temp table logs as select user_id,item,t ts,5 rating from actions where t<?",
            [cutoff],
        )
        graph.execute("create table neighbors(seed,item,weight)")
        populate_neighbors(graph, db)
        edges = defaultdict(list)
        for a, b, w in graph.execute("select * from neighbors"):
            edges[a].append((b, w))
        popular = [
            row[0]
            for row in db.execute(
                "select item from logs group by item order by count(*) desc,item"
            ).fetchall()
        ]
        trend = trending.recent_popularity(db, cutoff)
        timeline = defaultdict(list)
        for seed, item, weight in trending.transitions(db).fetchall():
            timeline[seed].append((item, weight))
        users = db.execute(
            """select list(item order by t desc,item) filter(t<?) history,
        first(item order by t,item) filter(t>=?) target from actions
        group by user_id having min(t)<? and max(t)>=? order by user_id""",
            [cutoff] * 4,
        ).fetchall()
    by_category = defaultdict(list)
    for item in popular:
        by_category[category[item]].append(item)
    if vectors:
        from functools import lru_cache

        from aislerank.recommendation.fusion import recommend
        from aislerank.retrieval.catalog_vectors import Channel
        from aislerank.retrieval.indexed import Indexed

        catalog = Indexed(index)
        channel = Channel(
            vectors, Path("data/raw/bge-small-en-v1.5"), catalog.catalog_id, catalog.count
        )
        with catalog.connect() as db:
            by_id = dict(db.execute("select id,parent from docs order by id"))
        ids = {parent: key for key, parent in reversed(by_id.items())}

        @lru_cache(maxsize=50000)
        def similar(seed):
            return [by_id[i] for i, _ in channel.neighbors(ids[seed], 20)]

        users.sort(key=lambda u: (u[0], u[1]))
    stats = []
    for history, target in users:
        seen = set(history)
        scores = Counter()
        for j, p in enumerate(history[:6]):
            for item, w in edges.get(p, ()):
                if item not in seen:
                    scores[item] += w / (1 + j)

        def rank(ranked, seen=seen, target=target):
            top = list(islice((i for i in ranked if i not in seen), 10))
            return 1 / log2(top.index(target) + 2) if target in top else 0

        ordered = sorted(scores, key=lambda i: (-scores[i], i))
        combined = chain(ordered, (i for i in popular if i not in scores))
        row = [
            rank(popular),
            rank(combined),
            len(history),
            bool(scores),
            rank(trending.recommend(history, lambda seed: edges.get(seed, ()), trend, 10)),
        ]
        row.append(
            rank(trending.next_items(history, lambda seed: timeline.get(seed, ()), popular, 10))
        )
        row.append(
            rank(trending.category_fill(history, ordered, popular, category, by_category, 10))
        )
        if vectors:
            row.append(
                rank(recommend(history, lambda seed: edges.get(seed, ()), similar, popular, 10))
            )
        stats.append(row)
    data = np.asarray(stats)
    report = {"cutoff": cutoff, "parents": len(parents), "training_graph_seeds": len(edges)}
    for name, mask in [
        ("all", data[:, 2] > 0),
        ("single", data[:, 2] == 1),
        ("multiple", data[:, 2] > 1),
        ("covered", data[:, 3] > 0),
    ]:
        subset = data[mask, :2]
        if not len(subset):
            continue
        hits = (subset > 0).astype(float)
        diff = hits[:, 1] - hits[:, 0]
        half = 1.96 * diff.std() / len(diff) ** 0.5
        report[name] = dict(
            users=len(subset),
            popular_hit10=hits[:, 0].mean(),
            neighbor_hit10=hits[:, 1].mean(),
            popular_ndcg10=subset[:, 0].mean(),
            neighbor_ndcg10=subset[:, 1].mean(),
            delta_ci95=[diff.mean() - half, diff.mean() + half],
        )
        new = data[mask, 4]
        report[name].update(
            trend_hit10=float((new > 0).mean()),
            trend_ndcg10=float(new.mean()),
            trend_delta_ci95=bootstrap((new > 0).astype(float) - hits[:, 1]),
        )
        seq = data[mask, 5]
        report[name].update(
            next_hit10=float((seq > 0).mean()),
            next_ndcg10=float(seq.mean()),
            next_delta_ci95=bootstrap((seq > 0).astype(float) - hits[:, 1]),
        )
        cat = data[mask, 6]
        report[name].update(
            category_hit10=float((cat > 0).mean()),
            category_ndcg10=float(cat.mean()),
            category_delta_ci95=bootstrap((cat > 0).astype(float) - hits[:, 1]),
        )
        if vectors:
            candidate = data[mask, 7]
            report[name].update(
                fusion_hit10=float((candidate > 0).mean()),
                fusion_ndcg10=float(candidate.mean()),
                fusion_delta_ci95=bootstrap((candidate > 0).astype(float) - hits[:, 1]),
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = measure(args.index, args.reviews, args.vectors)
    print(report)
    out = args.output or args.index.parent / (
        "fusion-holdout.json" if args.vectors else "neighbor-holdout.json"
    )
    out.write_text(json.dumps(report, indent=2))
