"""Durable outbox delivery and read-only SQLite imports."""

import argparse
import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from sqlalchemy import text

from aislerank.config import Settings
from aislerank.data.shared import SharedFeedback, migrate


def import_events(store, path, origin):
    digest = hashlib.sha256()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        count = 0
        rows = db.execute("""select e.id,e.user visitor,e.item,e.kind,e.ts,e.request,e.position,
        coalesce(c.received,e.ts) received,c.experiment,f.catalog,f.source,f.line,f.vector
        from events e left join event_context c using(id) left join search_features f using(id) order by e.id""")
        traced = db.execute(
            "select 1 from sqlite_master where type='table' and name='event_trace'"
        ).fetchone()
        has_dwell = db.execute("select 1 from sqlite_master where name='event_dwell'").fetchone()
        for record in rows:
            meta = (
                db.execute(
                    "select session,trace,assignments from event_trace where id=?", (record["id"],)
                ).fetchone()
                if traced
                else None
            )
            session, trace, assignments = meta or (None, None, None)
            row = dict(record, origin=origin, session=session, trace=trace, assignments=assignments)
            dwell = (
                db.execute(
                    "select dwell_ms from event_dwell where id=?", (record["id"],)
                ).fetchone()
                if has_dwell
                else None
            )
            row["dwell_ms"] = dwell[0] if dwell else None
            store.insert(row)
            with store.engine.connect() as conn:
                actual = dict(
                    conn.execute(text("select * from rank_activity where id=:id"), row)
                    .mappings()
                    .one()
                )
            row["session_id"] = row.pop("session")
            row["trace_id"] = row.pop("trace")
            if row["assignments"] is not None:
                row["assignments"] = json.loads(row["assignments"])
            if row["vector"] is not None:
                row["vector"] = json.loads(row["vector"])
            actual.pop("ad_id", None)
            actual.pop("campaign_id", None)
            if row != actual:
                raise ValueError("Migration mismatch")
            digest.update(json.dumps(row, sort_keys=True).encode())
            count += 1
    return count, digest.hexdigest()


def dispatch(engine, producer):
    with engine.begin() as db:
        batch = (
            db.execute(
                text("""select a.id event_id,visitor user_id,item product_id,kind,ts,request request_id,position,
        received,dwell_ms,experiment,origin,attempts,session_id,trace_id,assignments,ad_id,campaign_id from rank_outbox o join rank_activity a using(id)
        where sent is null and due<=now() order by due limit 250 for update of o skip locked""")
            )
            .mappings()
            .all()
        )
        if not batch:
            return 0
        delivered = set()

        def ack(err, msg):
            if err is None:
                delivered.add(msg.key().decode())

        for row in batch:
            topic = {
                "live": "aisle-feedback",
                "legacy": "aisle-legacy-feedback",
                "synthetic": "aisle-feedback",
            }[row["origin"]]
            producer.produce(
                topic + ".dead" if row["attempts"] >= 5 else topic,
                key=row["event_id"],
                value=json.dumps(dict(row)),
                on_delivery=ack,
            )
        producer.flush(6)
        db.execute(
            text("""update rank_outbox set sent=now(),dead=attempts>=5 where id=any(:ids)"""),
            {"ids": list(delivered)},
        )
        failed = [r["event_id"] for r in batch if r["event_id"] not in delivered]
        if failed:
            db.execute(
                text(
                    """update rank_outbox set attempts=attempts+1,due=now()+interval '1 second'*power(2,least(8,attempts)) where id=any(:ids)"""
                ),
                {"ids": failed},
            )
        return len(batch)


def main():
    from confluent_kafka import KafkaException, Producer
    from sqlalchemy.exc import OperationalError

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["upgrade", "import", "run"])
    parser.add_argument("--sqlite", type=Path)
    args = parser.parse_args()
    settings = Settings()
    store = SharedFeedback(settings)
    if args.command == "upgrade":
        return migrate(store.engine)
    if args.command == "import":
        print(
            import_events(
                store,
                args.sqlite,
                "synthetic" if settings.event_origin == "synthetic" else "legacy",
            )
        )
        return
    producer = Producer(
        {
            "bootstrap.servers": os.environ["KAFKA_BOOTSTRAP_SERVERS"],
            "enable.idempotence": True,
            "message.timeout.ms": 5000,
        }
    )
    next_cleanup = 0
    while True:
        try:
            if time.monotonic() >= next_cleanup:
                with store.engine.begin() as conn:
                    conn.execute(
                        text("delete from rank_lists where created<now()-interval '1 day'")
                    )
                next_cleanup = time.monotonic() + 3600
            if not dispatch(store.engine, producer):
                time.sleep(0.25)
        except (OperationalError, KafkaException, BufferError) as error:
            print("outbox retry", type(error).__name__, flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
