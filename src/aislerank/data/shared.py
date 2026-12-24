"""Transactional feedback, exposure attribution and versioned recent history."""

import json
import time
from pathlib import Path

from fastapi import HTTPException
from redis import Redis, RedisError
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url


def connect(dsn):
    return create_engine(
        make_url(dsn).set(drivername="postgresql+psycopg"),
        pool_pre_ping=True,
        pool_size=8,
        max_overflow=8,
        pool_timeout=2,
        connect_args={"connect_timeout": 3, "options": "-c statement_timeout=5000"},
    )


def migrate(engine):
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(Path(__file__).with_name("migrations")))
    config.attributes["engine"] = engine
    command.upgrade(config, "head")


class SharedFeedback:
    def __init__(self, settings):
        self.engine = connect(settings.postgres_dsn)
        self.cache = (
            Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_timeout=0.08,
                socket_connect_timeout=0.08,
            )
            if settings.redis_url
            else None
        )
        self.origin = settings.event_origin
        self.layers = {exp.id: exp.layer for exp in settings.experiments}

    def register(
        self,
        visitor,
        request,
        result,
        strategy,
        query=None,
        session=None,
        trace=None,
        assignments=None,
        surface=None,
        served=None,
    ):
        cards = [[p.product_id, p.source.dataset, p.source.record_id] for p in result.items]
        with self.engine.begin() as db:
            db.execute(
                text("""insert into rank_lists(id,visitor,catalog,strategy,query,cards,session_id,trace_id,assignments)
              values(:id,:u,:catalog,:s,:q,cast(:cards as jsonb),:session,:trace,cast(:assignments as jsonb))"""),
                dict(
                    id=request,
                    session=session,
                    trace=trace,
                    assignments=json.dumps(assignments),
                    u=visitor,
                    catalog=result.catalog_id,
                    s=strategy,
                    q=query,
                    cards=json.dumps(cards),
                ),
            )
            groups = {
                key: value
                for key, value in (assignments or {}).items()
                if self.layers.get(key, surface) == surface
            }
            if surface and groups:
                db.execute(
                    text("""insert into experiment_lists(request,assigned,served,surface,visitor)
                  values(:r,cast(:data as jsonb),:actual,:surface,:u)"""),
                    dict(
                        r=request,
                        data=json.dumps(groups),
                        actual=served or strategy,
                        surface=surface,
                        u=visitor,
                    ),
                )
        return result.model_copy(update={"request_id": request})

    def attribute(self, event, visitor):
        with self.engine.connect() as db:
            row = db.execute(
                text("""select catalog,strategy,query,cards,session_id,trace_id,assignments from rank_lists
              where visitor=:u and id=:id and created>now()-interval '1 day'"""),
                dict(u=visitor, id=event.request_id),
            ).first()
        if not row or event.position > len(row.cards):
            raise HTTPException(409, "请刷新商品列表。")
        item, source, line = row.cards[event.position - 1]
        if (
            getattr(event, "session_id", None) not in (None, row.session_id)
            or item != event.product_id
            or event.source_dataset not in (None, source)
            or event.source_record_id not in (None, line)
            or event.catalog_id not in (None, row.catalog)
            or event.experiment not in (None, row.strategy)
        ):
            raise HTTPException(409, "请刷新商品列表。")
        return event.model_copy(
            update=dict(
                user_id=visitor,
                session_id=row.session_id,
                trace_id=row.trace_id,
                assignments=row.assignments,
                source_dataset=source,
                source_record_id=line,
                catalog_id=row.catalog,
                experiment=row.strategy,
                search_query=row.query,
                event_time=int(time.time()),
            )
        )

    def record(self, event, vector=None):
        return self.insert(
            dict(
                id=event.event_id,
                session=event.session_id,
                trace=event.trace_id,
                assignments=json.dumps(event.assignments),
                visitor=event.user_id,
                item=event.product_id,
                kind=event.kind,
                dwell_ms=getattr(event, "dwell_ms", None),
                ts=event.event_time or int(time.time()),
                request=event.request_id,
                position=event.position,
                received=int(time.time()),
                experiment=event.experiment,
                catalog=event.catalog_id,
                source=event.source_dataset,
                line=event.source_record_id,
                vector=json.dumps(vector) if vector else None,
                origin="synthetic" if event.user_id.startswith("sim-") else self.origin,
            )
        )

    def insert(self, row):
        with self.engine.begin() as db:
            created = db.execute(
                text("""insert into rank_activity(id,visitor,item,kind,ts,request,position,received,experiment,catalog,source,line,vector,origin,session_id,trace_id,assignments,dwell_ms) values
              (:id,:visitor,:item,:kind,:ts,:request,:position,:received,:experiment,:catalog,:source,:line,
              cast(:vector as jsonb),:origin,:session,:trace,cast(:assignments as jsonb),:dwell_ms) on conflict(id) do nothing returning id"""),
                {"session": None, "trace": None, "assignments": None, "dwell_ms": None, **row},
            ).scalar()
            if not created:
                return False
            from aislerank.commerce.ads import settle

            settle(db, row)
            db.execute(text("insert into rank_outbox(id) values(:id)"), row)
            if row["kind"] != "impression":
                db.execute(
                    text("""insert into rank_profiles values(:visitor,1)
                  on conflict(visitor) do update set generation=rank_profiles.generation+1"""),
                    row,
                )
        return True

    def recent(self, user):
        with self.engine.connect() as db:
            generation = db.execute(
                text("select generation from rank_profiles where visitor=:u"), {"u": user}
            ).scalar()
            if generation is None:
                return []
            key = f"rank:recent:{self.engine.url.database}:{user}:{generation}"
            if self.cache:
                try:
                    cached = self.cache.get(key)
                    if cached:
                        items = json.loads(cached)
                        if isinstance(items, list) and all(isinstance(i, str) for i in items):
                            return items
                except (RedisError, ValueError):
                    pass
            history = list(
                db.execute(
                    text("""select item from rank_activity where visitor=:u and kind!='impression'
               group by item order by max(ts) desc,item limit 20"""),
                    {"u": user},
                ).scalars()
            )
        if self.cache:
            try:
                self.cache.setex(key, 300, json.dumps(history))
            except RedisError:
                pass
        return history
