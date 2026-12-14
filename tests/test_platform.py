"""Run on the CI services or a dedicated local PostgreSQL database."""

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from aislerank.config import Settings


@pytest.mark.skipif(
    not os.getenv("TEST_RANK_DSN"), reason="Set TEST_RANK_DSN to run integration tests"
)
def test_replicas_and_delivery(monkeypatch):
    from confluent_kafka import Consumer, Producer
    from sqlalchemy import text

    from aislerank.api.routes import Event
    from aislerank.data.shared import SharedFeedback, migrate
    from aislerank.data.worker import dispatch
    from aislerank.evaluation.feedback_job import snapshot
    from aislerank.recommendation.recommender import Feedback

    cfg = Settings(postgres_dsn=os.environ["TEST_RANK_DSN"], redis_url=os.environ["TEST_REDIS_URL"])
    a, b = SharedFeedback(cfg), SharedFeedback(cfg)
    migrate(a.engine)
    token = uuid4().hex
    user = "sim-" + token
    event = Event(
        event_id=token,
        user_id=user,
        request_id=token,
        position=1,
        product_id="p",
        kind="click",
        catalog_id=token,
    )
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(lambda s: s.record(event, [0] * 5), [a, b] * 4)) == 1
    assert b.recent(user) == a.recent(user) == ["p"]
    assert a.cache.ping()
    from redis import RedisError

    def unavailable(*args):
        raise RedisError("unavailable")

    with monkeypatch.context() as cache:
        cache.setattr(a.cache, "get", unavailable)
        cache.setattr(a.cache, "setex", unavailable)
        assert a.recent(user) == ["p"]
    with Feedback(":memory:").connect() as db:
        snapshot(a.engine, db, token, "live", 2**40)
        assert db.execute("select count(*) from events").fetchone()[0] == 0
        snapshot(a.engine, db, token, "synthetic", 2**40)
        assert db.execute("select count(*) from events").fetchone()[0] == 1

    class Offline:
        def produce(self, topic, key, value, on_delivery):
            on_delivery(TimeoutError(), None)

        def flush(self, seconds):
            return 0

    assert dispatch(a.engine, Offline())
    with a.engine.begin() as db:
        attempts, waiting = db.execute(
            text("select attempts,sent is null and due>now() from rank_outbox where id=:id"),
            dict(id=token),
        ).one()
        assert attempts == 1 and waiting
        db.execute(text("update rank_outbox set due=now() where id=:id"), dict(id=token))
    broker = {"bootstrap.servers": os.environ["TEST_KAFKA"]}
    assert dispatch(a.engine, Producer({**broker, "enable.idempotence": True}))
    with a.engine.connect() as db:
        assert db.execute(
            text("select sent is not null from rank_outbox where id=:id"), dict(id=token)
        ).scalar()
    consumer = Consumer({**broker, "group.id": token, "auto.offset.reset": "earliest"})
    try:
        consumer.subscribe(["aisle-feedback"])
        for _ in range(20):
            if any(
                msg.key() == token.encode()
                for msg in consumer.consume(500, timeout=1)
                if not msg.error()
            ):
                break
        else:
            pytest.fail("Kafka delivery timeout")
    finally:
        consumer.close()
        for store in (a, b):
            store.cache.close()
            store.engine.dispose()
