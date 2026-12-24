"""Learn a bounded relevance adjustment from matched search impressions."""

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from aislerank.recommendation.recommender import Feedback


def load_weights(path, catalog):
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf8"))
    weights = np.asarray(data.get("weights"), dtype=float)
    if (
        data.get("catalog") != catalog
        or data.get("version") != 1
        or weights.shape != (5,)
        or not np.isfinite(weights).all()
        or np.abs(weights).sum() > 1.000001
    ):
        raise ValueError("Feature or catalog mismatch")
    return weights.tolist()


def pairs(db, catalog, now):
    # Compare clicked cards to skipped cards above them in the same list.
    return db.execute(
        """
    WITH impressions AS (
      SELECT user,request,position,item,source,line,min(ts) AS shown,vector,coalesce(experiment,'') AS strategy
      FROM events JOIN search_features USING(id) LEFT JOIN event_context USING(id)
      WHERE kind='impression' AND catalog=?
      GROUP BY user,request,position,item,source,line,vector,strategy
    ), labels AS (
      SELECT i.*, EXISTS(
        SELECT 1 FROM events e JOIN search_features f USING(id) LEFT JOIN event_context c USING(id)
        WHERE e.user=i.user AND e.request=i.request AND e.item=i.item AND e.position=i.position
          AND coalesce(c.experiment,'')=i.strategy AND f.catalog=? AND f.source=i.source AND f.line=i.line
          AND e.kind IN ('click','favorite','cart','purchase')
          AND e.ts BETWEEN i.shown AND i.shown+1800
      ) positive FROM impressions i
      WHERE i.shown<=?
    )
    SELECT a.user,a.request,a.shown,a.vector,b.vector,a.position FROM labels a JOIN labels b
    ON a.user=b.user AND a.request=b.request AND a.strategy=b.strategy AND b.position<a.position AND b.item<>a.item
    WHERE a.positive AND NOT b.positive ORDER BY a.shown,a.user,a.request,a.position,b.position
    """,
        (catalog, catalog, now - 1800),
    ).fetchall()


def attribution(db, catalog, now):
    rows = db.execute(
        """
        WITH actions AS (
          SELECT user,request,position,item,source,line,kind,ts,coalesce(experiment,'') strategy
          FROM events JOIN search_features USING(id) LEFT JOIN event_context USING(id)
          WHERE catalog=? AND ts<=?
        ), shown AS (
          SELECT user,request,position,item,source,line,strategy,min(ts) start
          FROM actions WHERE kind='impression' GROUP BY user,request,position,item,source,line,strategy
        ), outcomes AS (
          SELECT s.*,max(a.kind='click') clicked,max(a.kind='favorite') saved,
            max(a.kind='cart') cart,max(a.kind='purchase') purchased
          FROM shown s JOIN actions a USING(user,request,position,item,source,line,strategy)
          WHERE s.start<=? AND a.ts BETWEEN s.start AND s.start+1800
          GROUP BY s.user,s.request,s.position,s.item,s.source,s.line,s.strategy
        )
        SELECT strategy,position,count(*),sum(clicked),sum(saved),sum(cart),sum(purchased)
        FROM outcomes GROUP BY strategy,position ORDER BY strategy,position
        """,
        (catalog, now, now - 1800),
    ).fetchall()
    return [
        dict(
            strategy=s,
            position=p,
            impressions=n,
            clicks=c,
            favorites=f,
            carts=a,
            purchases=b,
            ctr=c / n,
        )
        for s, p, n, c, f, a, b in rows
    ]


def train(db, catalog, output, now, debias=False):
    samples = pairs(db, catalog, now)
    groups = list(dict.fromkeys((u, r) for u, r, *_ in samples))
    report = dict(pairs=len(samples), requests=len(groups), catalog=catalog, published=False)
    report["position_metrics"] = attribution(db, catalog, now)
    if len(groups) < 30:
        return report
    split = set(groups[: int(0.8 * len(groups))])
    train_mask = np.array([(u, r) in split for u, r, *_ in samples])
    x = np.array([np.array(json.loads(a)) - json.loads(b) for _, _, _, a, b, _ in samples])
    times = np.array([t for _, _, t, *_ in samples])[train_mask]
    half_life = 30 * 86400
    recency = np.exp2(np.maximum(-12, (times - times.max()) / half_life))
    report["half_life_days"] = 30
    if debias:
        cutoff = int(min(t for u, r, t, *_ in samples if (u, r) not in split))
        stats = attribution(db, catalog, cutoff - 1)
        rates = {}
        for row in stats:
            totals = rates.setdefault(row["position"], [1, 10])
            totals[0] += row["clicks"]
            totals[1] += row["impressions"]
        ctr = {p: c / n for p, (c, n) in rates.items()}
        first = ctr.get(1, 0.1)
        ips = np.array(
            [
                min(10, max(1, first / ctr.get(pos, first)))
                for u, r, _, a, b, pos in samples
                if (u, r) in split
            ]
        )
        report["position_ctr"] = ctr
        report["max_ips"] = float(ips.max())
        baseline = LogisticRegression(fit_intercept=False).fit(
            np.vstack([x[train_mask], -x[train_mask]]),
            np.repeat([1, 0], train_mask.sum()),
            sample_weight=np.tile(recency, 2),
        )
        base = x[~train_mask] @ baseline.coef_[0]
        report["baseline_accuracy"] = float(np.mean((base > 0) + 0.5 * (base == 0)))
        recency *= ips / ips.mean()
    model = LogisticRegression(fit_intercept=False).fit(
        np.vstack([x[train_mask], -x[train_mask]]),
        np.repeat([1, 0], train_mask.sum()),
        sample_weight=np.tile(recency, 2),
    )
    weights = model.coef_[0]
    weights /= max(1, np.abs(weights).sum())
    predictions = x[~train_mask] @ weights
    report.update(
        validation_pairs=len(predictions),
        pair_accuracy=float(np.mean((predictions > 0) + 0.5 * (predictions == 0))),
    )
    if report["pair_accuracy"] > 0.5 and report["pair_accuracy"] >= report.get(
        "baseline_accuracy", 0
    ):
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(version=1, catalog=catalog, weights=weights.tolist())))
        temp.replace(output)
        report["published"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (
        closing(sqlite3.connect(args.index.resolve().as_uri() + "?mode=ro", uri=True)) as index,
        closing(Feedback(args.events).connect()) as db,
    ):
        catalog = index.execute("select catalog from manifest").fetchone()[0]
        print(json.dumps(train(db, catalog, args.output, int(time.time()))))
