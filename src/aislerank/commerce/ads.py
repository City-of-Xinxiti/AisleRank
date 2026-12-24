"""Page-qualified sponsored listings, reserved CPC and transactional settlement."""

import json
import logging
import time
from hashlib import sha256
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException, Request
from pydantic import Field
from redis import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from aislerank.retrieval.query import parse
from aislerank.retrieval.relations import classify
from aislerank.schemas.catalog import ContractModel, NonEmptyText, Price


class Campaign(ContractModel):
    name: NonEmptyText
    product_id: NonEmptyText
    keywords: list[NonEmptyText] = Field(default_factory=list, max_length=20)
    category: str = ""
    brand: str = ""
    low: Price | None = None
    high: Price | None = None
    currency: str = "USD"
    bid: int = Field(gt=0, le=100000000)
    daily: int = Field(gt=0, le=10**12)
    hourly: int = Field(gt=0, le=10**12)
    cap: int = Field(default=3, ge=1, le=100)
    starts: int = Field(default=0, ge=0)
    ends: int = Field(default=253402300799, le=253402300799)
    draft: bool = False
    billing: Literal["cpc", "ocpm"] = "cpc"


JOIN = " from campaigns c join ad_groups g on g.campaign=c.id join creatives a on a.group_id=g.id "
FIELDS = (
    "select c.*,g.target,g.bid,g.cap,a.id ad_id,a.item,a.dataset,a.line,a.brand,a.category,a.title "
)


def mount(routes, require, engine):
    @routes.post("/ads/campaigns")
    def create(spec: Campaign, request: Request):
        user = require(request, "admin", "advertiser")
        item = request.app.state.service.get_product(spec.product_id).item
        tag = classify(item.title.casefold())
        if spec.billing == "ocpm" and request.app.state.settings.ad_pricing == "legacy":
            raise HTTPException(422, "当前投放模式支持 CPC，请选择按点击计费。")
        if (
            spec.ends <= spec.starts
            or not spec.bid <= spec.hourly <= spec.daily
            or (spec.low is not None and spec.high is not None and spec.low > spec.high)
        ):
            raise HTTPException(422, "请检查时间、出价和预算。")
        cid, gid, aid = [uuid4().hex for _ in range(3)]
        target = spec.model_dump(
            include={"keywords", "category", "brand", "low", "high", "currency", "billing"}
        )
        with engine(request).begin() as db:
            db.execute(
                text(
                    "insert into campaigns values(:id,:u,:name,:status,:starts,:ends,:daily,:hourly)"
                ),
                dict(
                    id=cid,
                    u=user["id"],
                    status="draft" if spec.draft else "pending",
                    **spec.model_dump(),
                ),
            )
            db.execute(
                text("insert into ad_groups values(:gid,:cid,cast(:t as jsonb),:bid,:cap)"),
                dict(gid=gid, cid=cid, t=json.dumps(target), bid=spec.bid, cap=spec.cap),
            )
            db.execute(
                text(
                    "insert into creatives values(:aid,:gid,:item,:dataset,:line,:brand,:cat,:title)"
                ),
                dict(
                    aid=aid,
                    gid=gid,
                    item=item.product_id,
                    dataset=item.source.dataset,
                    line=item.source.record_id,
                    brand=tag.brand,
                    cat=tag.accessory or tag.family or item.source.dataset,
                    title=item.title,
                ),
            )
        return {"id": cid, "ad_id": aid}

    @routes.get("/ads/campaigns")
    def campaigns(request: Request):
        user = require(request, "admin", "advertiser")
        with engine(request).connect() as db:
            rows = db.execute(
                text(
                    FIELDS
                    + ",stats.*"
                    + JOIN
                    + """ cross join lateral (select count(seen) impressions,count(clicked) clicks,coalesce(sum(price) filter(where charged is not null),0) spend from ad_delivery where campaign=c.id) stats where c.owner=:u or :admin order by c.name"""
                ),
                dict(u=user["id"], admin=user["role"] == "admin"),
            )
            return [dict(row) for row in rows.mappings()]

    @routes.post("/ads/campaigns/{cid}/{action}")
    def update(
        cid: str,
        action: Literal["approve", "reject", "pause", "resume", "submit", "end"],
        request: Request,
    ):
        actor = require(request, "advertiser", "admin")
        if action in ("approve", "reject") and actor["role"] != "admin":
            raise HTTPException(403, "请由管理员审核。")
        states = {
            "approve": ("pending", "active"),
            "reject": ("pending", "rejected"),
            "submit": ("draft", "pending"),
            "pause": ("active", "paused"),
            "resume": ("paused", "active"),
            "end": ("active", "ended"),
        }
        previous, new = states[action]
        with engine(request).begin() as db:
            if not db.execute(
                text(
                    "update campaigns set status=:new where id=:id and status=:old and (owner=:u or :admin) returning id"
                ),
                dict(id=cid, new=new, old=previous, u=actor["id"], admin=actor["role"] == "admin"),
            ).scalar():
                raise HTTPException(409, "当前计划无法执行该操作。")
            db.execute(
                text("insert into rank_audit(action,details) values(:a,cast(:d as jsonb))"),
                dict(a=action, d=json.dumps(dict(plan=cid, actor=actor["id"]))),
            )
        return {"status": new}


def matches(ad, p, query):
    t = ad.target
    if (p.source.dataset, p.source.record_id) != (ad.dataset, ad.line):
        return False
    if t["keywords"] and not any(k.casefold() in query for k in t["keywords"]):
        return False
    if t["category"] and t["category"].casefold() != ad.category.casefold():
        return False
    if t["brand"] and t["brand"].casefold() not in p.title.casefold():
        return False
    if t["low"] is not None or t["high"] is not None:
        if (
            p.price is None
            or p.currency != t["currency"]
            or p.price < (t["low"] or 0)
            or (t["high"] is not None and p.price > t["high"])
        ):
            return False
    return True


def mix(
    store,
    result,
    request,
    visitor,
    key,
    mode,
    diagnostics=None,
    pricing="legacy",
    reserve=1,
    holdout=0,
):
    from aislerank.commerce.auction import clear, estimates

    if mode == "off" or request.sort != "relevance" or request.group_id or len(result.items) < 3:
        return result
    items = {p.product_id: p for p in result.items}
    query = (request.query + " " + parse(request.query).query).casefold()
    try:
        with store.engine.begin() as db:
            db.execute(text("set local lock_timeout='80ms'"))
            rows = db.execute(
                text(
                    FIELDS
                    + JOIN
                    + """where exists(select 1 from shoppers where id=c.owner and role in ('admin','advertiser')) and a.item=any(:ids) and c.status='active' and c.starts<=:now and c.ends>:now order by g.bid desc,c.id limit 64"""
                ),
                dict(ids=list(items), now=int(time.time())),
            ).mappings()
            pool = [a for a in rows if matches(a, items[a.item], query)]
            if not pool:
                return result
            if holdout:
                from aislerank.services.releases import assignment

                exp = f"{pricing}-{mode}-{holdout}-{result.catalog_id}"
                control = assignment(visitor, exp, {"control": holdout}) == "control"
                db.execute(
                    text(
                        "insert into ad_trials(request,visitor,control,experiment) values(:r,:u,:c,:e)"
                    ),
                    dict(r=key, u=visitor, c=control, e=exp),
                )
                if control:
                    return result
            day = int(time.time()) // 86400
            keys = {
                a.id: f"ads:limit:{day}:{a.ad_id}:" + sha256(visitor.encode()).hexdigest()
                for a in pool
            }
            if store.cache:
                try:
                    limited = store.cache.mget([keys[a.id] for a in pool])
                    pool = [a for a, hit in zip(pool, limited, strict=True) if not hit]
                except RedisError:
                    pass
            eligible = []
            for ad in pool:
                if not db.execute(
                    text("select id from campaigns where id=:id and status='active' for update"),
                    dict(id=ad.id),
                ).scalar():
                    continue
                params = dict(c=ad.id, u=visitor, a=ad.ad_id)
                usage = db.execute(
                    text("""select coalesce(sum(price) filter(where charged is not null or created>now()-interval '10 minutes'),0) daily,coalesce(sum(price) filter(where (charged is not null or created>now()-interval '10 minutes') and created>=date_trunc('hour',now(),'UTC')),0) hourly,
                count(seen) filter(where visitor=:u and ad_id=:a) observed, count(*) filter(where visitor=:u and ad_id=:a and (seen is not null or created>now()-interval '10 minutes')) freq
                from ad_delivery where campaign=:c and created>=date_trunc('day',now(),'UTC') and (charged is not null or seen is not null or created>now()-interval '10 minutes')"""),
                    params,
                ).one()
                if usage.observed >= ad.cap and store.cache:
                    try:
                        store.cache.setex(keys[ad.id], 300, "1")
                    except RedisError:
                        pass
                remaining = min(ad.daily - usage.daily, ad.hourly - usage.hourly)
                if remaining > 0 and usage.freq < ad.cap:
                    eligible.append((remaining, ad))
            if not eligible:
                return result
            forecasts = estimates(db, [a.ad_id for _, a in eligible]) if pricing != "legacy" else {}
            chosen = clear(eligible, forecasts, pricing, reserve)
            if not chosen:
                return result
            ad, price, billing, details = chosen
            pos = 3 if mode == "fixed" else (2 if details["runner_up"] else 3)
            params = dict(c=ad.id, u=visitor, a=ad.ad_id)
            db.execute(
                text(
                    "insert into ad_delivery(request,ad_id,campaign,visitor,position,price,mode,reason,billing,pricing,forecasts) values(:r,:a,:c,:u,:p,:v,:m,:t,:bill,:algo,cast(:details as jsonb))"
                ),
                dict(
                    **params,
                    r=key,
                    p=pos,
                    v=price,
                    m=mode,
                    t=json.dumps(ad.target),
                    bill=billing,
                    algo=pricing,
                    details=json.dumps(details),
                ),
            )
            selected = items[ad.item]
            cards = [p for p in result.items if p is not selected]
            cards.insert(
                pos - 1, selected.model_copy(update={"ad_id": ad.ad_id, "campaign_id": ad.id})
            )
            return result.model_copy(update={"items": cards})
    except SQLAlchemyError:
        if diagnostics is not None:
            diagnostics["fallback"] = True
        logging.getLogger("aislerank").warning("Ad selection unavailable")
    return result


def settle(db, row):
    args = dict(r=row["request"], u=row["visitor"], p=row["position"])
    ad = db.execute(
        text(
            "select ad_id,campaign,created>now()-interval '10 minutes' valid from ad_delivery where request=:r and visitor=:u and position=:p for update"
        ),
        args,
    ).first()
    if not ad:
        return
    db.execute(
        text("update rank_activity set ad_id=:a,campaign_id=:c where id=:id"),
        dict(a=ad.ad_id, c=ad.campaign, id=row["id"]),
    )
    if not ad.valid:
        return
    if row["kind"] == "impression":
        db.execute(
            text(
                "update ad_delivery set seen=now(),charged=case when billing='ocpm' then now() else charged end where request=:r and seen is null"
            ),
            args,
        )
    if row["kind"] == "click":
        db.execute(
            text(
                "update ad_delivery set clicked=now(),charged=coalesce(charged,now()) where request=:r and seen is not null and clicked is null"
            ),
            args,
        )
