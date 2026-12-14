"""Replay feedback to PostgreSQL and a Kafka topic using stable event ids."""

import json
import os
from contextlib import closing

from aislerank.config import Settings
from aislerank.recommendation.recommender import Feedback


def export():
    import psycopg
    from confluent_kafka import Producer

    producer = Producer(
        {
            "bootstrap.servers": os.environ["KAFKA_BOOTSTRAP_SERVERS"],
            "enable.idempotence": True,
            "message.timeout.ms": 15000,
        }
    )
    failures = []

    def delivered(err, message):
        if err:
            failures.append(err)

    with (
        psycopg.connect(os.environ["RANK_POSTGRES_DSN"]) as dest,
        closing(Feedback(Settings().feedback_db).connect()) as src,
    ):
        dest.execute("""CREATE TABLE IF NOT EXISTS rank_events (
         event_id text PRIMARY KEY,user_id text,product_id text,kind text,ts bigint,request_id text,position int,sent boolean default false)""")
        dest.commit()
        dest.execute(
            "ALTER TABLE rank_events ADD COLUMN IF NOT EXISTS received bigint, ADD COLUMN IF NOT EXISTS experiment text"
        )
        rows = src.execute(
            "SELECT e.id,user,item,kind,ts,request,position,coalesce(c.received,e.ts),c.experiment FROM events e LEFT JOIN event_context c ON c.id=e.id ORDER BY e.rowid"
        )
        while batch := rows.fetchmany(500):
            with dest.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO rank_events(event_id,user_id,product_id,kind,ts,request_id,position,received,experiment) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                    batch,
                )
            dest.commit()
        while events := dest.execute(
            "SELECT event_id,user_id,product_id,kind,ts,request_id,position,coalesce(received,ts),experiment FROM rank_events WHERE NOT sent ORDER BY ts,event_id LIMIT 500 FOR UPDATE SKIP LOCKED"
        ).fetchall():
            for event in events:
                payload = dict(
                    zip(
                        "event_id user_id product_id kind ts request_id position received experiment".split(),
                        event,
                        strict=True,
                    )
                )
                producer.produce(
                    "aisle-feedback", key=event[0], value=json.dumps(payload), on_delivery=delivered
                )
            if producer.flush(20) or failures:
                raise RuntimeError("Kafka delivery incomplete")
            dest.execute(
                "UPDATE rank_events SET sent=true WHERE event_id=ANY(%s)", ([e[0] for e in events],)
            )
            dest.commit()


if __name__ == "__main__":
    export()
