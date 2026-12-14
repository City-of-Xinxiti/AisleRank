"""Recency-weighted positive events and a catalog-bound popularity list."""

import argparse
import json
from collections import Counter
from pathlib import Path

HALF_LIFE = 90 * 86400000


def category_fill(history, ranked, popular, category, by_category, limit):
    from itertools import chain

    seen = set(history)
    result = []
    prior = by_category.get(category.get(history[0]), ()) if history else ()
    for item in chain(ranked, prior, popular):
        if item not in seen:
            result.append(item)
            seen.add(item)
            if len(result) == limit:
                break
    return result


def recent_popularity(db, cutoff):
    return dict(
        db.execute(
            """select item,sum(pow(2.0,(ts-?)/?)) score from logs
        where ts<? group by item order by score desc,item""",
            [cutoff, HALF_LIFE, cutoff],
        ).fetchall()
    )


def transitions(db):
    return db.execute("""with seq as (
      select user_id,item,ts from logs qualify row_number() over(partition by user_id order by ts desc,item)<=30
    ), links as (
      select a.item seed,b.item item,count(*) n from seq a join seq b using(user_id)
      where a.ts<b.ts group by 1,2
    ), counts as (select item,count(*) m from logs group by item),
    scored as (select seed,item,n/(n+2.0)*n/pow(m,.2) score from links join counts using(item))
    select * from scored qualify row_number() over(partition by seed order by score desc,item)<=30""")


def next_items(history, neighbors, popular, limit):
    from itertools import chain, islice

    seen = set(history)
    scores = Counter()
    for j, seed in enumerate(history[:6]):
        edges = list(neighbors(seed))
        best = max((w for _, w in edges), default=0)
        for item, w in edges:
            if item not in seen:
                scores[item] += w / (best + 0.3) / (1 + j)
    ranked = sorted(scores, key=lambda i: (-scores[i], i))
    return list(
        islice(chain(ranked, (i for i in popular if i not in seen and i not in scores)), limit)
    )


def recommend(history, neighbors, trend, limit):
    seen = set(history)
    scores = Counter()
    peak = next(iter(trend.values()), 1) or 1
    for position, item in enumerate(trend):
        if position >= limit + len(seen):
            break
        scores[item] = 0.025 * trend[item] / peak
    for j, seed in enumerate(history[:6]):
        for item, weight in neighbors(seed):
            scores[item] += weight * (0.5 + (trend.get(item, 0) / peak) ** 0.25) / (j + 1)
    return sorted((i for i in scores if i not in seen), key=lambda i: (-scores[i], i))[:limit]


def build(path, reviews, out):
    import duckdb

    from aislerank.retrieval.indexed import Indexed

    index = Indexed(path)
    with index.connect() as db:
        category = dict(db.execute("select parent,source from docs order by id desc"))
        parents = list(category)
    with duckdb.connect() as conn:
        conn.read_parquet(str(reviews)).create_view("raw")
        conn.execute("create table catalog as select unnest(?) item", [parents])
        conn.execute("""create temp table logs as select user_id,item,min(ts) ts from raw
            semi join catalog using(item) where rating>=4 and user_id is not null group by 1,2""")
        cutoff = conn.execute("select max(ts)+1 from logs").fetchone()[0]
        data = recent_popularity(conn, cutoff)
        popular = [
            r[0]
            for r in conn.execute(
                "select item from logs group by item order by count(*) desc,item"
            ).fetchall()
        ]
    temp = out.with_suffix(".tmp")
    temp.write_text(
        json.dumps(
            dict(
                catalog=index.catalog_id,
                cutoff=cutoff,
                half_life_ms=HALF_LIFE,
                items=data,
                popular=popular,
            )
        )
    )
    temp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("path", "reviews", "out"):
        p.add_argument(key, type=Path)
    build(**vars(p.parse_args()))
