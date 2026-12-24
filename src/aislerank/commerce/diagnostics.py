"""Operational metrics for signed browser requests and tool calls."""

from datetime import date
from typing import Literal

from fastapi import Query, Request
from pydantic import Field
from sqlalchemy import text

from aislerank.schemas.catalog import ContractModel


class ClientError(ContractModel):
    kind: Literal["script", "promise", "render", "api", "resource"]
    code: str = Field(
        pattern=r"^(?:[0-9]{3}|unknown|network|TypeError|Error|SyntaxError|ReferenceError|RangeError)$"
    )
    version: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,48}$")


DATES = """created>=coalesce(cast(:start as date)::timestamp at time zone 'UTC',now()-interval '30 days')
and created<coalesce((cast(:end as date)+1)::timestamp at time zone 'UTC',now())"""


def mount(routes, require, engine):
    @routes.post("/client-errors")
    def report(request: Request, payload: ClientError):
        args = dict(actor=request.state.visitor, **payload.model_dump())
        with engine(request).begin() as db:
            db.execute(text("select pg_advisory_xact_lock(hashtextextended(:actor,7))"), args)
            ok = db.scalar(
                text("""insert into client_errors
            select :actor,m,:kind,:code,:version from (select floor(extract(epoch from now())/60) m) t
            where (select count(*) from client_errors where actor=:actor and minute=m)<10
            on conflict do nothing returning true"""),
                args,
            )
        return {"recorded": bool(ok)}

    @routes.get("/admin/tool-audits")
    def audits(
        request: Request,
        tool: str = "",
        status: str = "",
        actor: str = "",
        request_id: str = "",
        offset: int = Query(0, ge=0),
        limit: int = Query(25, ge=1, le=100),
    ):
        require(request, "admin")
        with engine(request).connect() as db:
            rows = db.execute(
                text("""select ts,details->>'request' request_id,details->>'actor' actor,
            details->>'tool' tool,details->>'status' status,details->>'attempts' attempts,
            details->>'duration' duration,details->>'remaining' remaining from rank_audit
            where action='tool' and (:tool='' or details->>'tool'=:tool)
            and (:status='' or details->>'status'=:status) and (:actor='' or details->>'actor'=:actor)
            and (:rid='' or details->>'request'=:rid) order by ts desc,id desc limit :lim offset :off"""),
                dict(tool=tool, status=status, actor=actor, rid=request_id, lim=limit, off=offset),
            )
            return [dict(row) for row in rows.mappings()]

    @routes.get("/analytics/diagnostics")
    def diagnostics(request: Request, start: date | None = None, end: date | None = None):
        require(request, "admin")
        with engine(request).connect() as db:

            def query(sql):
                return [
                    dict(row)
                    for row in db.execute(text(sql), dict(start=start, end=end)).mappings()
                ]

            return dict(
                errors=query(f"""select version,kind,code,count(*) requests from
             (select *,to_timestamp(minute*60) created from client_errors) t where {DATES}
             group by version,kind,code order by requests desc"""),
                prompts=query(f"""select version,prompt_version,count(*) requests,round(avg(successful::int),4) success,
             round(avg(latency)::numeric,2) mean_ms,sum(cost) cost from commerce_metrics where surface='agent' and {DATES}
             group by version,prompt_version order by requests desc"""),
                tools=query(f"""select details->>'tool' tool,details->>'status' status,count(*) requests
             from (select ts created,details from rank_audit where action='tool') t where {DATES}
             group by 1,2 order by requests desc"""),
            )

    @routes.get("/analytics/experiments")
    def experiments(request: Request, start: date | None = None, end: date | None = None):
        require(request, "admin")
        with engine(request).connect() as db:
            rows = db.execute(
                text(f"""with lists as (select * from experiment_lists where {DATES})
            select pair.key experiment,pair.value variant,l.surface,l.served,count(*) requests,
            count(distinct l.visitor) users,sum(s.views) views,sum(s.clicks) clicks,sum(s.orders) orders
            from lists l cross join lateral jsonb_each_text(l.assigned) pair
            cross join lateral (
                select count(distinct a.position) filter(where kind='impression') views,
                count(distinct a.position) filter(where kind='click') clicks,
                count(distinct o.order_id) orders
                from rank_activity a left join attributed_orders o on a.kind='click' and a.request=o.request
                  and a.position=o.position and o.paid between to_timestamp(a.received) and to_timestamp(a.received)+interval '24 hours'
                where a.request=l.request and a.visitor=l.visitor
            ) s group by 1,2,3,4 order by 1,2,3,4"""),
                dict(start=start, end=end),
            )
            return [dict(row) for row in rows.mappings()]
