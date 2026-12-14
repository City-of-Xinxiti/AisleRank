"""Versioned Amazon title index and time-stamped review projection."""

import hashlib
import json
import sqlite3
from pathlib import Path

import duckdb

OUT = Path("data/processed/v4")
RAW = Path("data/raw/amazon_reviews_2023")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("*/*.jsonl"))
    versions = {}
    for f in files:
        with f.open("rb") as stream:
            versions[f.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    db = sqlite3.connect(OUT / "titles.db")
    db.execute("BEGIN")
    db.execute("drop table if exists titles")
    db.execute(
        "create virtual table titles using fts5(title, parent unindexed, source unindexed, line unindexed)"
    )
    for f in sorted((RAW / "metadata").glob("*.jsonl")):
        with f.open(encoding="utf8") as stream:
            db.executemany(
                "insert into titles values(?,?,?,?)",
                (
                    (x.get("title"), x.get("parent_asin"), f.name, i)
                    for i, x in enumerate(map(json.loads, stream), 1)
                ),
            )
    count = db.execute("select count(*) from titles").fetchone()[0]
    db.commit()
    db.close()
    conn = duckdb.connect(config={"threads": 4, "memory_limit": "4GB"})
    conn.execute("""COPY (select sha256(user_id) as user_id,parent_asin as item,asin,rating,timestamp as ts
    from read_json('data/raw/amazon_reviews_2023/reviews/*.jsonl',format='newline_delimited',
    columns={user_id:'VARCHAR',parent_asin:'VARCHAR',asin:'VARCHAR',rating:'DOUBLE',timestamp:'BIGINT'}))
    TO 'data/processed/v4/reviews.parquet' (FORMAT parquet)""")
    n, users = conn.execute(
        "select count(*),count(distinct user_id) from 'data/processed/v4/reviews.parquet'"
    ).fetchone()
    report = dict(records=count, reviews=n, users=users, sha256=versions)
    print(report)
    (OUT / "snapshot.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
