"""Account data rights and scheduled retention for the shared platform."""

import argparse
import hashlib
import json
import os
import time

from fastapi import HTTPException, Request, Response
from sqlalchemy import text

DAYS = dict(events=180, chats=90, preferences=180, traces=30, audit=90, billing=365, receipts=7)
OWNED = dict(
    chats="owner",
    preferences="owner",
    preference_metadata="owner",
    checkpoints="owner",
    rank_lists="visitor",
    rank_activity="visitor",
    ad_trials="visitor",
    client_errors="actor",
    experiment_lists="visitor",
)


def cleanup(db, apply=False):
    days = {**DAYS, **dict(db.execute(text("select kind,days from retention")).all())}
    counts = {}
    now = int(time.time())
    cutoff = {k: now - n * 86400 for k, n in days.items()}

    def expire(table, condition, kind):
        command = "delete" if apply else "select count(*)"
        q = db.execute(text(f"{command} from {table} where {condition}"), dict(t=cutoff[kind]))
        counts[table] = q.rowcount if apply else q.scalar()

    expire("logins", "expires<now()", "events")
    expire("rank_outbox", "id in (select id from rank_activity where received<:t)", "events")
    if apply:
        db.execute(
            text(
                "update rank_profiles set generation=generation+1 where visitor in (select visitor from rank_activity where received<:t)"
            ),
            dict(t=cutoff["events"]),
        )
    expire("rank_activity", "received<:t", "events")
    expire("rank_lists", "created<to_timestamp(:t)", "events")
    expire("attributed_orders", "paid<to_timestamp(:t)", "events")
    expire("commerce_metrics", "created<to_timestamp(:t)", "events")
    expire("chats", "updated<to_timestamp(:t)", "chats")
    expire("checkpoints", "saved<:t", "traces")
    expire("rank_audit", "ts<to_timestamp(:t)", "audit")
    expire("experiment_lists", "created<to_timestamp(:t)", "events")
    expire("client_errors", "minute*60<:t", "traces")
    expire("tool_quota", "minute*60+60<:t", "events")
    expire("ad_trials", "created<to_timestamp(:t)", "events")
    expire("ad_delivery", "created<to_timestamp(:t)", "billing")
    lock = " for update" if apply else ""
    counts.update(preferences=0, receipts=0)
    for owner, records in db.execute(text("select owner,records from preference_metadata" + lock)):
        old = json.loads(records)
        keep = [
            r
            for r in old
            if r.get("updated_at", 0) >= cutoff["preferences"]
            and (r.get("expires_at") or now + 1) > now
        ]
        counts["preferences"] += len(old) - len(keep)
        if apply and len(keep) != len(old):
            db.execute(
                text("update preferences set items=:i where owner=:u"),
                dict(i=json.dumps([r["text"] for r in keep]), u=owner),
            )
            db.execute(
                text("update preference_metadata set records=:i where owner=:u"),
                dict(i=json.dumps(keep), u=owner),
            )
    for owner, sid, raw in db.execute(
        text(
            "select owner,sid,state from chats where updated>=to_timestamp(:chat_cutoff) and state::jsonb->'receipts' != '{}'::jsonb"
            + lock
        ),
        dict(chat_cutoff=cutoff["chats"]),
    ):
        state = json.loads(raw)
        old = state["receipts"]
        state["receipts"] = {
            k: v for k, v in old.items() if v.get("saved", 0) >= cutoff["receipts"]
        }
        counts["receipts"] += len(old) - len(state["receipts"])
        if apply and len(old) != len(state["receipts"]):
            db.execute(
                text("update chats set state=:s where owner=:u and sid=:id"),
                dict(s=json.dumps(state), u=owner, id=sid),
            )
    if apply:
        db.execute(
            text("insert into rank_audit(action,details) values('cleanup',cast(:d as jsonb))"),
            dict(d=json.dumps(counts)),
        )
    return dict(days=days, counts=counts)


def mount(routes, require, engine, clear):
    @routes.get("/admin/retention")
    def preview(request: Request):
        require(request, "admin")
        with engine(request).connect() as db:
            return cleanup(db)

    @routes.post("/admin/retention")
    def configure(days: dict[str, int], request: Request):
        require(request, "admin")
        with engine(request).begin() as db:
            for k, v in days.items():
                if k not in DAYS or not 1 <= v <= 3650:
                    raise HTTPException(422, "保留期限为 1 至 3650 天。")
                db.execute(
                    text(
                        "insert into retention values(:k,:v) on conflict(kind) do update set days=excluded.days"
                    ),
                    dict(k=k, v=v),
                )
            return cleanup(db)

    @routes.get("/users/export")
    def export(request: Request, response: Response):
        user = require(request)
        response.headers["Cache-Control"] = "no-store"
        with engine(request).connect() as db:
            return {
                "account": user,
                **{
                    t: [
                        dict(row)
                        for row in db.execute(
                            text(f"select * from {t} where {col}=:u"), dict(u=user["id"])
                        ).mappings()
                    ]
                    for t, col in OWNED.items()
                },
            }

    @routes.delete("/users/history")
    @routes.delete("/users/account")
    def erase(request: Request, response: Response):
        args = dict(u=require(request)["id"])
        cancel = request.url.path.endswith("/account")
        with engine(request).begin() as db:
            db.execute(
                text(
                    "delete from rank_outbox where id in (select id from rank_activity where visitor=:u)"
                ),
                args,
            )
            db.execute(text("select pg_advisory_xact_lock(hashtextextended(:u,1))"), args)
            actor = hashlib.sha256(args["u"].encode()).hexdigest()[:24]
            db.execute(text("delete from tool_quota where actor=:a"), dict(a=actor))
            db.execute(
                text(
                    "update rank_audit set details=details-'actor' where action='tool' and details->>'actor'=:a"
                ),
                dict(a=actor),
            )
            for t, col in OWNED.items():
                db.execute(text(f"delete from {t} where {col}=:u"), args)
            db.execute(
                text("update rank_profiles set generation=generation+1 where visitor=:u"), args
            )
            db.execute(
                text(
                    "delete from attributed_orders where request in (select id from commerce_metrics where actor=:u)"
                ),
                args,
            )
            db.execute(text("update commerce_metrics set actor=null where actor=:u"), args)
            db.execute(text("update ad_delivery set visitor=null where visitor=:u"), args)
            if cancel:
                db.execute(text("delete from rank_profiles where visitor=:u"), args)
                db.execute(text("delete from shoppers where id=:u"), args)
                db.execute(
                    text(
                        "update rank_audit set details=details-'actor'-'subject' where details->>'actor'=:u or details->>'subject'=:u"
                    ),
                    args,
                )
                clear(response)
            db.execute(
                text("insert into rank_audit(action,details) values(:a,'{}')"),
                dict(a="cancel" if cancel else "erase"),
            )
        return {"ok": True}


if __name__ == "__main__":
    from aislerank.data.shared import connect

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true")
    group.add_argument("--admin")
    args = parser.parse_args()
    with connect(os.environ["RANK_POSTGRES_DSN"]).begin() as db:
        if args.admin:
            if not db.execute(
                text("update shoppers set role='admin' where email=:e returning id"),
                dict(e=args.admin.casefold()),
            ).scalar():
                parser.error("请先注册邮箱。")
        else:
            print(json.dumps(cleanup(db, args.apply)))
