"""Materialize current hourly Kafka upserts into Feast Redis."""

import json
import os
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from confluent_kafka import Consumer
from feast import FeatureStore

os.chdir(
    os.environ.get("RANK_FEAST_REPO", Path(__file__).resolve().parents[3] / ".tools/rank-local")
)
store = FeatureStore(repo_path=".")
consumer = Consumer(
    {
        "bootstrap.servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092"),
        "group.id": "rank-online-v5",
        "enable.auto.commit": False,
        "auto.offset.reset": "earliest",
    }
)
consumer.subscribe(["aisle-hourly"])
values = defaultdict(dict)
last_write = 0
try:
    while True:
        messages = consumer.consume(500, timeout=1)
        dirty = set()
        # Redis accepts one update per entity and event-time second.
        if messages and int(time.time()) <= last_write:
            time.sleep(max(0, last_write + 1 - time.time()))
        now = int(time.time())
        for msg in messages:
            if msg.error():
                raise RuntimeError(msg.error())
            if not msg.value():
                continue
            row = {**json.loads(msg.key() or b"{}"), **json.loads(msg.value())}
            key = (row["user_id"], row["bucket"])
            if row["kind"] in ("click", "impression") and key[1] == now - now % 3600:
                values[key][row["kind"]] = row["total"]
                dirty.add(key)
        if dirty:
            frame = pd.DataFrame(
                [
                    dict(
                        user_id=u,
                        event_timestamp=datetime.fromtimestamp(now, UTC),
                        clicks=values[u, b].get("click", 0),
                        impressions=values[u, b].get("impression", 0),
                    )
                    for u, b in dirty
                ]
            )
            store.write_to_online_store("rank_hourly", frame)
            last_write = now
        for key in list(values):
            if key[1] <= now - 3600:
                del values[key]
finally:
    consumer.close()
