"""Daily request cohorts, split by strategy and delivery mode."""

import logging
from datetime import date

from fastapi import Request
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError


def record(service, key, surface, version, visitor, items, elapsed, slot, fallback=False):
    try:
        with service.feedback.engine.begin() as db:
            db.execute(
                text("""insert into commerce_metrics(id,surface,version,category,actor,latency,items,slot,served,mode,fallback)
            values(:id,:s,:v,:c,:u,:ms,:n,:slot,:served,:mode,:fallback) on conflict do nothing"""),
                dict(
                    id=key,
                    s=surface,
                    v=version,
                    c=items[0].source.dataset if items else "",
                    u=visitor,
                    ms=elapsed * 1000,
                    n=len(items),
                    slot=slot,
                    fallback=fallback,
                    served=any(p.ad_id for p in items),
                    mode=service.settings.ad_mode if surface == "search" else "off",
                ),
            )
    except SQLAlchemyError:
        logging.getLogger("aislerank").warning("Metric write failed")


SQL = """
with cohort as (
select (m.created at time zone 'UTC')::date as day,m.*,events.*,orders.sales,d.clicked,d.charged,d.seen,d.price,d.billing
from commerce_metrics m
left join ad_delivery d on d.request=m.id
cross join lateral (
 select count(distinct position) filter(where kind='impression') views,
 count(distinct position) filter(where kind='click') clicks,
 count(distinct position) filter(where kind='click' and exists(select from rank_activity imp where imp.request=m.id and imp.visitor=m.actor and imp.kind='impression' and imp.position=ev.position and imp.received<=ev.received)) exposed_clicks,
 count(distinct position) filter(where kind='click' and ad_id is null) organic,
 bool_or(kind in ('click','favorite','cart')) engaged,bool_or(kind='cart') cart
 from rank_activity ev where request=m.id and visitor=m.actor and received between floor(extract(epoch from m.created)) and extract(epoch from m.created)+600
) events
cross join lateral (
 select sum(o.cents) sales from attributed_orders o
 where o.request=m.id and exists(select 1 from rank_activity a where a.request=m.id and a.visitor=m.actor
 and a.kind='click' and a.position=o.position and to_timestamp(a.received) between o.paid-interval '24 hours' and o.paid
 and a.received<=extract(epoch from m.created)+600)
) orders
where m.created >= coalesce(cast(:start as date)::timestamp at time zone 'UTC',now()-interval '30 days')
and m.created < coalesce((cast(:end as date)+1)::timestamp at time zone 'UTC',now())
and (:version='' or m.version=:version) and (:category='' or m.category=:category))
select day,surface,version,category,mode,count(*) requests,count(distinct actor) users,
round(avg((items>0)::int),4) coverage,
round(avg(coalesce(successful,engaged,false)::int),4) success,
round(sum(exposed_clicks)/nullif(sum(views),0),4) ctr,
round(sum(clicks)/nullif(count(distinct actor),0),4) depth,
round(count(*) filter(where cart and clicks>0)::numeric/nullif(count(*) filter(where clicks>0),0),4) cart_rate,
case when exists(select from attributed_orders) then round(count(sales)::numeric/nullif(count(*) filter(where clicks>0),0),4) end cvr,
round(sum(sales)/nullif(count(distinct actor),0),2) cents_per_user,
count(*) filter(where slot and not served) unfilled,count(*) filter(where fallback) fallbacks,
sum(organic) organic_clicks,round(avg(served::int) filter(where slot),4) fill,
count(seen) ad_views,count(clicked) ad_clicks,coalesce(sum(price) filter(where charged is not null and billing='cpc'),0) simulated_cpc_total,coalesce(sum(price) filter(where charged is not null),0) simulated_total,
round((percentile_cont(.95) within group(order by latency))::numeric,2) p95_ms,sum(cost) cost
from cohort group by day,surface,version,category,mode order by day desc,surface,version
"""


def mount(routes, require, engine):
    @routes.get("/analytics/ads")
    def ads(request: Request, start: date | None = None, end: date | None = None):
        from aislerank.commerce.auction import attribution, lift

        require(request, "admin")
        with engine(request).connect() as db:
            return dict(credit=attribution(db, start, end), lift=lift(db, start, end))

    @routes.get("/analytics/offline")
    def offline(
        request: Request,
        version: str = "",
        category: str = "",
        start: date | None = None,
        end: date | None = None,
    ):
        require(request, "admin")
        with engine(request).connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    text(
                        """select (created at time zone 'UTC')::date as day,surface,version,category,metric,value from offline_metrics where (:v='' or version=:v) and (:c='' or category=:c) and (created at time zone 'UTC')::date between coalesce(cast(:s as date),date '1970-01-01') and coalesce(cast(:e as date),date '9999-12-31') order by created desc"""
                    ),
                    dict(s=start, e=end, v=version, c=category),
                ).mappings()
            ]

    @routes.get("/analytics/summary")
    def summary(
        request: Request,
        start: date | None = None,
        end: date | None = None,
        version: str = "",
        category: str = "",
    ):
        require(request, "admin")
        with engine(request).connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    text(SQL), dict(start=start, end=end, version=version, category=category)
                ).mappings()
            ]
