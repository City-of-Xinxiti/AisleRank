"""Build an immutable search snapshot. All request paths use the same row key."""

import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from aislerank.data.catalog import iter_catalog
from aislerank.retrieval.query import ATTRS, text_evidence
from aislerank.retrieval.relations import FAMILIES, Target, relation

VERSION = 2
FLAGS = {name: 1 << i for i, name in enumerate(ATTRS)}
SCHEMA = """
CREATE TABLE manifest(version INTEGER, catalog TEXT, records INTEGER);
CREATE TABLE docs(id INTEGER PRIMARY KEY,parent TEXT,source TEXT,line TEXT,title TEXT,
 price REAL,currency TEXT,rating REAL,votes INTEGER,flags INTEGER);
CREATE TABLE payload(id INTEGER PRIMARY KEY, body BLOB);
CREATE TABLE links(family TEXT,label TEXT,id INTEGER,PRIMARY KEY(family,label,id)) WITHOUT ROWID;
CREATE VIRTUAL TABLE words USING fts5(title,details,tokenize='porter unicode61',content='');
CREATE TABLE neighbors(seed TEXT,item TEXT,weight REAL,PRIMARY KEY(seed,item)) WITHOUT ROWID;
"""


def add_reviews(db, path):
    import duckdb

    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB"}) as c:
        c.read_parquet(str(path)).create_view("logs")
        populate_neighbors(db, c)


def populate_neighbors(db, c):
    # Bound pair expansion for very active reviewers. Keep distinct recent parents.
    c.execute("""create temp table positive as
      select user_id,item,max(ts) t from logs where rating>=4 and user_id is not null
      and item is not null group by user_id,item
      qualify row_number() over(partition by user_id order by t desc,item)<=30""")
    c.execute("""create temp table counts as select item,count(*) n from positive group by item""")
    result = c.execute("""with edges as (
       select a.item seed,b.item item,count(*) n from positive a join positive b using (user_id)
       where a.item<>b.item group by a.item,b.item having count(*)>=2
    ), scored as (select e.seed,e.item,e.n/sqrt(a.n*b.n)*e.n/(e.n+5) weight
      from edges e join counts a on a.item=e.seed join counts b on b.item=e.item)
    select * from scored qualify row_number() over(partition by seed order by weight desc,item)<=30
    order by seed,item""")
    while rows := result.fetchmany(5000):
        db.executemany("insert into neighbors values(?,?,?)", rows)


def build(paths, output, reviews=None):
    paths = sorted(paths, key=lambda p: p.name)
    if not paths or len(set(p.name for p in paths)) != len(paths):
        raise ValueError("Expected unique catalog file names")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(f".{uuid4().hex}.part")
    try:
        with closing(sqlite3.connect(temp)) as db:
            db.executescript(SCHEMA)
            db.execute("PRAGMA cache_size=-131072")
            db.execute("BEGIN")
            digest = hashlib.sha256(str(VERSION).encode())
            count = 0
            patterns = {a: re.compile(pattern) for a, pattern in ATTRS.items()}
            for path in paths:
                for product in iter_catalog(path):
                    count += 1
                    body = product.model_dump_json().encode()
                    digest.update(body + b"\n")
                    title = product.title
                    details = " ".join([*product.features, *product.description])
                    text = (title + " " + details).casefold()
                    flags = sum(
                        FLAGS[a]
                        for a, pattern in patterns.items()
                        if pattern.search(text) and text_evidence(text, a)
                    )
                    db.execute(
                        "INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (
                            count,
                            product.product_id,
                            path.name,
                            product.source.record_id,
                            title,
                            product.price,
                            product.currency,
                            product.average_rating,
                            product.rating_number,
                            flags,
                        ),
                    )
                    db.execute("INSERT INTO payload VALUES(?,?)", (count, body))
                    db.execute(
                        "INSERT INTO words(rowid,title,details) VALUES(?,?,?)",
                        (count, title, details[:1800]),
                    )
                    for family in (*FAMILIES, "wound wash"):
                        ok, label = relation(Target(family), title)
                        if ok or label:
                            db.execute("INSERT INTO links VALUES(?,?,?)", (family, label, count))
                print(path.name, count, flush=True)
            if not count:
                raise ValueError("Empty catalog")
            db.execute("CREATE INDEX parent_lookup ON docs(parent,id)")
            db.execute("CREATE INDEX popular ON docs(votes DESC,rating DESC,id)")
            if reviews:
                add_reviews(db, reviews)
                with reviews.open("rb") as stream:
                    digest.update(hashlib.file_digest(stream, "sha256").digest())
            version = digest.hexdigest()[:20]
            db.execute("insert into manifest values(?,?,?)", (VERSION, version, count))
            db.commit()
            if db.execute("pragma quick_check").fetchone() != ("ok",):
                raise ValueError("Index integrity check failed")
            print(
                json.dumps(
                    dict(
                        catalog=version,
                        records=count,
                        edges=db.execute("select count(*) from neighbors").fetchone()[0],
                    )
                )
            )
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metadata", type=Path, default=Path("data/raw/amazon_reviews_2023/metadata")
    )
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/v4/catalog-v2.db"))
    args = parser.parse_args()
    build(args.metadata.glob("meta_*.jsonl"), args.output, args.reviews)
