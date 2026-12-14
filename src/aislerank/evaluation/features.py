"""Historical product features using strictly earlier review timestamps."""

import json
from pathlib import Path

import duckdb


def run():
    db = duckdb.connect()
    db.execute("""
    CREATE TEMP TABLE historical AS
    SELECT user_id,product_id,timestamp,asin,source,record_id,rating,
        count(*) OVER history AS previous_reviews,
        avg(rating) OVER history AS previous_rating,
        max(timestamp) OVER history AS feature_time,
        count(*) OVER (PARTITION BY user_id ORDER BY timestamp RANGE BETWEEN 2592000000 PRECEDING AND 1 PRECEDING) AS user_reviews_30d
    FROM read_json_auto('data/processed/search_sample/events.jsonl')
    WINDOW history AS (PARTITION BY product_id ORDER BY timestamp RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
    """)
    rows, parents, variants, violations = db.execute("""
    SELECT count(*),count(distinct product_id),count(distinct asin),count(*) FILTER(WHERE feature_time>=timestamp)
    FROM historical""").fetchone()
    if violations:
        raise ValueError("Feature timestamp overlap")
    db.execute("COPY historical TO 'data/processed/history.parquet' (FORMAT PARQUET)")
    Path("data/processed/features.json").write_text(
        json.dumps(
            dict(rows=rows, parents=parents, variants=variants, violations=violations), indent=2
        )
    )


if __name__ == "__main__":
    run()
