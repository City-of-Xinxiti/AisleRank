"""Signed gateway accounts and owner-scoped shopping data."""

import json
import time
from typing import Literal
from uuid import uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import EmailStr, Field
from sqlalchemy import text

from aislerank.api.identity import authenticate
from aislerank.commerce import ads, diagnostics, metrics, retention
from aislerank.schemas.catalog import ContractModel


def gateway_only(request: Request):
    if getattr(request.state, "service", None):
        raise HTTPException(403, "请使用购物账号。")


routes = APIRouter(dependencies=[Depends(authenticate), Depends(gateway_only)])
hasher = PasswordHasher()
ttl = 7 * 86400


def engine(r):
    return r.app.state.service.feedback.engine


def require(r, *roles):
    with engine(r).connect() as db:
        row = (
            db.execute(
                text("select id,email,role,favorites,cart from shoppers where id=:u"),
                {"u": r.state.visitor},
            )
            .mappings()
            .first()
        )
    if not row:
        raise HTTPException(401, "请登录。")
    if roles and row.role not in roles:
        raise HTTPException(403, "当前账号无权限。")
    return dict(row)


class Login(ContractModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    merge: bool = False
    favorites: list[str] = Field(default_factory=list, max_length=500)


def clear(resp):
    for k in ("aisle_account", "aisle_csrf"):
        resp.delete_cookie(k, path="/")


def issue(r, resp, db, owner):
    session = uuid4().hex
    exp = int(time.time()) + ttl
    db.execute(
        text("insert into logins values (:s,:u,to_timestamp(:e))"), dict(s=session, u=owner, e=exp)
    )
    token = jwt.encode(
        dict(sub=owner, jti=session, exp=exp, iat=int(time.time()), aud="aisle"),
        r.app.state.settings.account_secret,
        algorithm="HS256",
    )
    for key, value in [("aisle_account", token), ("aisle_csrf", session)]:
        resp.set_cookie(
            key,
            value,
            max_age=ttl,
            httponly=key == "aisle_account",
            secure=r.app.state.settings.environment in ("production", "staging"),
            samesite="strict",
        )


@routes.get("/internal/account")
def resolve(request: Request):
    try:
        payload = jwt.decode(
            request.headers.get("x-account", ""),
            request.app.state.settings.account_secret,
            algorithms=["HS256"],
            audience="aisle",
            options={"require": ["exp", "jti", "sub"]},
        )
    except jwt.InvalidTokenError as exc:
        raise HTTPException(401, "请重新登录。") from exc
    with engine(request).connect() as db:
        valid = db.execute(
            text("select 1 from logins where owner=:u and id=:s and expires>now()"),
            dict(u=payload["sub"], s=payload["jti"]),
        ).scalar()
    if not valid:
        raise HTTPException(401, "请重新登录。")
    return {"user": payload["sub"], "csrf": payload["jti"]}


@routes.post("/auth/register")
@routes.post("/auth/login")
def login(data: Login, request: Request, response: Response):
    email = str(data.email).casefold()
    visitor = request.state.visitor
    if visitor.startswith("acct-"):
        raise HTTPException(409, "请先退出账号。")
    with engine(request).begin() as db:
        if request.url.path.endswith("/register"):
            owner = "acct-" + uuid4().hex
            if not db.execute(
                text(
                    "insert into shoppers(id,email,password) values(:u,:e,:p) on conflict(email) do nothing returning id"
                ),
                dict(u=owner, e=email, p=hasher.hash(data.password)),
            ).scalar():
                raise HTTPException(409, "邮箱已注册。")
        else:
            row = db.execute(
                text("select id,password from shoppers where email=:e"), dict(e=email)
            ).first()
            try:
                if not row or not hasher.verify(row.password, data.password):
                    raise HTTPException(401, "邮箱或密码有误。")
            except VerifyMismatchError as exc:
                raise HTTPException(401, "邮箱或密码有误。") from exc
            owner = row.id
        if data.merge:
            existing = db.execute(
                text("select favorites from shoppers where id=:u for update"), dict(u=owner)
            ).scalar()
            liked = list(dict.fromkeys(existing + data.favorites))[:500]
            db.execute(
                text("update shoppers set favorites=cast(:i as jsonb) where id=:u"),
                dict(i=json.dumps(liked), u=owner),
            )
            db.execute(
                text(
                    "update chats set owner=:u where owner=:v and not exists(select 1 from chats c where c.owner=:u and c.sid=chats.sid)"
                ),
                dict(u=owner, v=visitor),
            )
            prefs = {}
            for u in (owner, visitor):
                records = db.execute(
                    text("select records from preference_metadata where owner=:u for update"),
                    dict(u=u),
                ).scalar()
                if records is not None:
                    for entry in json.loads(records):
                        if (entry.get("expires_at") or time.time() + 1) > time.time():
                            prefs.setdefault(entry["text"], entry)
                else:
                    items = db.execute(
                        text("select items from preferences where owner=:u"), dict(u=u)
                    ).scalar()
                    for item in json.loads(items or "[]"):
                        prefs.setdefault(
                            item,
                            dict(
                                text=item,
                                id=uuid4().hex,
                                updated_at=int(time.time()),
                                source="legacy",
                            ),
                        )
            merged = list(prefs.values())[:20]
            db.execute(
                text(
                    "insert into preferences values(:u,:i) on conflict(owner) do update set items=excluded.items"
                ),
                dict(u=owner, i=json.dumps([p["text"] for p in merged])),
            )
            db.execute(
                text(
                    "insert into preference_metadata values(:u,:i) on conflict(owner) do update set records=excluded.records"
                ),
                dict(u=owner, i=json.dumps(merged)),
            )
            for table in ("preferences", "preference_metadata", "checkpoints"):
                db.execute(text(f"delete from {table} where owner=:v"), dict(v=visitor))
        issue(request, response, db, owner)
    response.delete_cookie("aisle_session")
    return {"id": owner}


@routes.get("/auth/me")
def me(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return require(request) if request.state.visitor.startswith("acct-") else {"role": "guest"}


@routes.post("/auth/{action}")
def session(action: Literal["refresh", "logout"], request: Request, response: Response):
    owner = require(request)["id"]
    with engine(request).begin() as db:
        deleted = db.execute(
            text("delete from logins where owner=:u and id=:s returning id"),
            dict(u=owner, s=request.headers.get("x-aisle-csrf")),
        ).scalar()
        if not deleted:
            raise HTTPException(401, "请重新登录。")
        if action == "refresh":
            issue(request, response, db, owner)
        else:
            clear(response)
    return {"ok": True}


class Shelf(ContractModel):
    kind: Literal["cart", "favorites"]
    item: str = Field(min_length=1, max_length=512)
    add: bool


@routes.post("/users/shelf")
def shelf(data: Shelf, request: Request):
    owner = require(request)["id"]
    with engine(request).begin() as db:
        items = db.execute(
            text(f"select {data.kind} from shoppers where id=:u for update"), dict(u=owner)
        ).scalar()
        items = [x for x in items if x != data.item]
        if data.add:
            items.append(data.item)
        db.execute(
            text(f"update shoppers set {data.kind}=cast(:i as jsonb) where id=:u"),
            dict(i=json.dumps(items[-500:]), u=owner),
        )
    return {"ok": True}


@routes.get("/admin/users")
def users(request: Request):
    require(request, "admin")
    with engine(request).connect() as db:
        return [
            dict(row)
            for row in db.execute(
                text("select id,email,role,created from shoppers order by created desc")
            ).mappings()
        ]


@routes.post("/admin/users/{owner}/{role}")
def grant(owner: str, role: Literal["shopper", "advertiser"], request: Request):
    require(request, "admin")
    with engine(request).begin() as db:
        if not db.execute(
            text("update shoppers set role=:r where id=:u and role!='admin' returning id"),
            dict(u=owner, r=role),
        ).scalar():
            raise HTTPException(404, "账号不可修改。")
        db.execute(
            text("insert into rank_audit(action,details) values('role',cast(:d as jsonb))"),
            dict(d=json.dumps(dict(actor=request.state.visitor, subject=owner, role=role))),
        )
        if role == "shopper":
            db.execute(
                text("update campaigns set status='paused' where owner=:u and status='active'"),
                dict(u=owner),
            )
    return {"ok": True}


ads.mount(routes, require, engine)
metrics.mount(routes, require, engine)
diagnostics.mount(routes, require, engine)
retention.mount(routes, require, engine, clear)
