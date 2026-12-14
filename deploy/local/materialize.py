"""Load the local Flink hourly upserts into the Feast online store."""

import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta

import pandas as pd
from confluent_kafka import Consumer, TopicPartition
from feast import FeatureStore
from stack import DEPLOY, STATE


def collect(run, expected):
    consumer = Consumer(
        {
            "bootstrap.servers": "127.0.0.1:9092",
            "group.id": "rank-check",
            "enable.auto.commit": False,
        }
    )
    rows = {}
    try:
        consumer.assign([TopicPartition("aisle-hourly", 0, 0)])
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            msg = consumer.poll(0.5)
            if msg is None:
                continue
            if msg.error():
                raise RuntimeError(str(msg.error()))
            key = json.loads(msg.key())
            if not key["user_id"].startswith(run + "-"):
                continue
            k = key["user_id"], key["bucket"], key["kind"]
            if msg.value() is None:
                rows.pop(k, None)
            else:
                rows[k] = json.loads(msg.value())["total"]
            if rows == expected:
                return rows
        raise TimeoutError(f"Flink output: {len(rows)} of {len(expected)} aggregates")
    finally:
        consumer.close()


def main():
    os.chdir(STATE)
    path = STATE / "hourly.parquet"
    os.environ["RANK_HOURLY_PATH"] = path.as_posix()
    sys.path.insert(0, str(DEPLOY / "features"))
    from features import hourly, visitor

    store = FeatureStore(repo_path=".")
    if sys.argv[1] == "--init":
        if not path.exists():
            pd.DataFrame(
                {
                    "user_id": pd.Series(dtype="string"),
                    "event_timestamp": pd.Series(dtype="datetime64[us, UTC]"),
                    "clicks": pd.Series(dtype="int64"),
                    "impressions": pd.Series(dtype="int64"),
                }
            ).to_parquet(path)
        store.apply([visitor, hourly])
        return
    run = sys.argv[1]
    expected = json.loads((STATE / run / "expected.json").read_text())
    rows = collect(run, {(u, b, k): n for u, b, k, n in expected})
    frame = pd.DataFrame(
        [
            dict(
                user_id=user,
                event_timestamp=datetime.fromtimestamp(bucket, UTC),
                clicks=rows.get((user, bucket, "click"), 0),
                impressions=rows.get((user, bucket, "impression"), 0),
            )
            for user, bucket in sorted({(u, b) for u, b, k in rows})
        ]
    )
    # Closed windows use the last second of their hour for late arrivals.
    closed = frame.event_timestamp.dt.floor("h") < pd.Timestamp.now(tz="UTC").floor("h")
    frame.loc[closed, "event_timestamp"] += pd.Timedelta(seconds=3599)
    frame.to_parquet(path)
    store.materialize(
        frame.event_timestamp.min().to_pydatetime() - timedelta(seconds=1),
        datetime.now(UTC) + timedelta(seconds=1),
    )
    print(f"Flink matched {len(rows)} counts. Feast materialized {len(frame)} user hours.")


if __name__ == "__main__":
    main()
