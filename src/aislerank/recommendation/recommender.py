"""Positive review co-occurrence and content fallback."""

import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
from math import sqrt

from sklearn.feature_extraction.text import HashingVectorizer

from aislerank.evaluation.funnel import stage


def interactions(path):
    with path.open(encoding="utf8") as rows:
        for line in rows:
            x = json.loads(line)
            if (x["rating"] or 0) >= 4:
                yield x


class Recommender:
    def __init__(self, products, events=()):
        self.catalog = {}
        for p in products:
            self.catalog.setdefault(p.product_id, p)
        self.ids = list(self.catalog)
        self.index = {p: i for i, p in enumerate(self.ids)}
        self.content = HashingVectorizer(
            n_features=32768, alternate_sign=False, stop_words="english"
        ).transform([p.title for p in self.catalog.values()])
        self.history = defaultdict(set)
        for event in events:
            if event["product_id"] in self.index:
                self.history[event["user_id"]].add(event["product_id"])
        counts = Counter()
        co = defaultdict(Counter)
        for items in self.history.values():
            counts.update(items)
            for a, b in combinations(sorted(items), 2):
                co[a][b] += 1
                co[b][a] += 1
        self.neighbors = {
            a: {b: n / sqrt(counts[a] * counts[b]) for b, n in edges.items()}
            for a, edges in co.items()
        }
        self.popular = counts

    def recommend(self, user_id, top_k=10, recent=(), mode="hybrid"):
        seen = self.history.get(user_id, set()) | set(recent).intersection(self.catalog)
        scores = Counter()
        if mode == "multi_interest" and seen:
            seeds = list(dict.fromkeys([i for i in recent if i in seen] + sorted(seen)))[:4]
            pools = []
            for seed in seeds:
                similarities = (self.content @ self.content[self.index[seed]].T).toarray().ravel()
                pools.append(
                    sorted(
                        (p for p in self.ids if p not in seen),
                        key=lambda p: (
                            -self.neighbors.get(seed, {}).get(p, 0) - similarities[self.index[p]],
                            -self.popular[p],
                            p,
                        ),
                    )[:top_k]
                )
            return list(dict.fromkeys(p for group in zip(*pools, strict=True) for p in group))[
                :top_k
            ]
        if seen and mode in ("hybrid", "itemcf"):
            for p in sorted(seen):
                scores.update(self.neighbors.get(p, {}))
        stage("itemcf", scores)
        if seen and mode in ("hybrid", "content"):
            rows = [self.index[p] for p in sorted(seen)]
            sims = (self.content @ self.content[rows].T).sum(axis=1).A1 / len(rows)
            scores.update({self.ids[i]: float(sims[i]) for i in sims.nonzero()[0]})
        stage("coarse", scores)
        ranked = sorted(
            (p for p in self.ids if p not in seen), key=lambda p: (-scores[p], -self.popular[p], p)
        )[:top_k]
        stage("fine", ranked, popular_fill=sum(p not in scores for p in ranked))
        return ranked


class Feedback:
    def __init__(self, path):
        self.path = path
        self.initialized = False

    def connect(self):
        db = sqlite3.connect(self.path)
        if self.initialized and str(self.path) != ":memory:":
            return db
        db.execute(
            "CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, user TEXT, item TEXT, kind TEXT, ts INTEGER, request TEXT, position INTEGER)"
        )
        db.execute("CREATE INDEX IF NOT EXISTS recent ON events(user,ts)")
        db.execute(
            "CREATE INDEX IF NOT EXISTS attribution ON events(user,request,position,item,ts)"
        )
        with db:
            db.execute(
                "create table if not exists event_dwell(id text primary key, dwell_ms integer)"
            )
            db.execute(
                "create table if not exists event_trace(id text primary key,session text,trace text,assignments text)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS event_context(id TEXT PRIMARY KEY,received INTEGER,experiment TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS search_features(id TEXT PRIMARY KEY,catalog TEXT,source TEXT,line TEXT,vector TEXT)"
            )
        self.initialized = True
        return db

    def record(self, event, vector=None):
        with closing(self.connect()) as db, db:
            cursor = db.execute(
                "INSERT OR IGNORE INTO events VALUES(?,?,?,?,coalesce(?,unixepoch()),?,?)",
                (
                    event.event_id,
                    event.user_id,
                    event.product_id,
                    event.kind,
                    event.event_time,
                    event.request_id,
                    event.position,
                ),
            )
            if cursor.rowcount and getattr(event, "dwell_ms", None):
                db.execute("insert into event_dwell values(?,?)", (event.event_id, event.dwell_ms))
            if cursor.rowcount:
                db.execute(
                    "insert into event_trace values(?,?,?,?)",
                    (
                        event.event_id,
                        getattr(event, "session_id", None),
                        getattr(event, "trace_id", None),
                        json.dumps(getattr(event, "assignments", None)),
                    ),
                )
                db.execute(
                    "INSERT INTO event_context VALUES(?,unixepoch(),?)",
                    (event.event_id, event.experiment),
                )
            if cursor.rowcount and vector is not None:
                db.execute(
                    "insert into search_features values(?,?,?,?,?)",
                    (
                        event.event_id,
                        event.catalog_id,
                        event.source_dataset,
                        event.source_record_id,
                        json.dumps(vector),
                    ),
                )
            return cursor.rowcount == 1

    def recent(self, user):
        with closing(self.connect()) as db:
            return [
                x[0]
                for x in db.execute(
                    "SELECT item FROM events WHERE user=? AND kind!='impression' GROUP BY item ORDER BY max(ts) DESC,item LIMIT 20",
                    (user,),
                )
            ]
