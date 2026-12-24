"""Two independent grades and a separate adjudicator for search releases."""

import argparse
import hashlib
import hmac
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from aislerank.evaluation.catalog_compare import read, read_catalog
from aislerank.retrieval.query import parse


def item_key(item):
    src = item["source"]
    return json.dumps([item["product_id"], src["dataset"], src["record_id"]], ensure_ascii=False)


def prepare(folder, index, matching, queries):
    from aislerank.config import Settings
    from aislerank.schemas.catalog import SearchRequest
    from aislerank.services.products import ProductService

    services = [
        ProductService(Settings(engine="indexed", index_path=index, matching_root=m))
        for m in (None, matching)
    ]
    pool = {}
    runs = []
    for row in read(queries):
        q = row["q"]
        run = dict(q=q, split=row["split"])
        for name, service in zip(("base", "candidate"), services, strict=True):
            result = service.search_products(SearchRequest(query=q, top_k=10))
            catalog = result.catalog_id
            run[name] = []
            for p in result.items:
                key = item_key(p.model_dump())
                run[name].append(key)
                pool[q, key] = dict(
                    q=q, key=key, title=p.title, catalog=catalog, split=row["split"]
                )
        runs.append(run)
    if not pool:
        raise ValueError("Empty review pool")
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in [("pool", pool.values()), ("runs", runs)]:
        (folder / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    (folder / "comparison.json").write_text(json.dumps(dict(base=dict(catalog=catalog))))
    print(len(runs), len(pool))


class Grade(BaseModel):
    key: str
    grade: int = Field(ge=0, le=3, strict=True)
    evidence: str = Field(min_length=1, max_length=500, pattern=r"\S")


def agreement(pairs):
    n = len(pairs)
    if not n:
        return dict(pairs=0, agreement=None, kappa=None)
    a, b = map(Counter, zip(*pairs, strict=True))
    observed = sum(x == y for x, y in pairs) / n
    expected = sum(a[i] * b[i] for i in range(4)) / n**2
    return dict(
        pairs=n,
        agreement=observed,
        kappa=(observed - expected) / (1 - expected) if expected < 1 else None,
    )


def queue(folder):
    catalog = read_catalog(folder)
    tasks = {}
    splits = {}
    for row in read(folder / "pool.jsonl"):
        q = parse(row["q"])
        if row["catalog"] != catalog or splits.setdefault(q.query, row["split"]) != row["split"]:
            raise ValueError("Review set overlap or catalog mismatch")
        if row["split"] != "test":
            continue
        key = hashlib.sha256(
            json.dumps(
                [catalog, q.query, sorted(q.required), sorted(q.excluded), json.loads(row["key"])]
            ).encode()
        ).hexdigest()
        tasks[key] = row
    if not tasks:
        raise ValueError("Empty test pool")
    with closing(sqlite3.connect(folder / "grades.db")) as db, db:
        db.execute(
            "create table if not exists grades(task text,role text,grade integer,evidence text,ts datetime default current_timestamp,primary key(task,role))"
        )
    return tasks


def votes(db):
    result = {}
    for task, role, grade, evidence in db.execute("select task,role,grade,evidence from grades"):
        result.setdefault(task, {})[role] = (grade, evidence)
    return result


def conflict(v):
    return "a" in v and "b" in v and v["a"][0] != v["b"][0]


def sign(data):
    secret = os.environ["RANK_REVIEW_SECRET"]
    if len(secret) < 32:
        raise ValueError("Review secret too short")
    return hmac.digest(secret.encode(), json.dumps(data, sort_keys=True).encode(), "sha256").hex()


def export(folder):
    tasks = queue(folder)
    with closing(sqlite3.connect(folder / "grades.db")) as db:
        records = votes(db)
    grades = {}
    pairs = []
    names = {}
    for key, row in tasks.items():
        v = records.get(key, {})
        if "a" not in v or "b" not in v or (conflict(v) and "judge" not in v):
            raise ValueError("Incomplete review")
        pairs.append((v["a"][0], v["b"][0]))
        g = v["judge" if conflict(v) else "a"][0]
        q = names.setdefault(parse(row["q"]), row["q"])
        grades.setdefault(q, {}).setdefault(str(g), []).append(row["key"])
    data = dict(
        catalog=read_catalog(folder),
        grades=grades,
        source="independent_human",
        format=2,
        stats=agreement(pairs),
    )
    data["signature"] = sign(data)
    return data


def verify(pool):
    data = dict(pool)
    signature = data.pop("signature", "")
    if (
        data.get("format") != 2
        or data.get("source") != "independent_human"
        or not hmac.compare_digest(signature, sign(data))
    ):
        raise ValueError("Independent review required")
    return data


def create(folder, credentials):
    tasks = queue(folder)
    if (
        set(credentials) != {"a", "b", "judge"}
        or len(set(credentials.values())) != 3
        or any(len(v) < 16 for v in credentials.values())
    ):
        raise ValueError("Three distinct review tokens required")
    app = FastAPI(docs_url=None, redoc_url=None)

    def role(token):
        for r, key in credentials.items():
            if hmac.compare_digest(token.encode(), key.encode()):
                return r
        raise HTTPException(403, "请填写标注口令。")

    @app.get("/", response_class=HTMLResponse)
    def ui():
        return Path(__file__).with_name("blind.html").read_text()

    @app.get("/next")
    def get(x_review: str = Header(default="")):
        who = role(x_review)
        with closing(sqlite3.connect(folder / "grades.db")) as db:
            records = votes(db)
        ids = sorted(
            k
            for k in tasks
            if who not in records.get(k, {}) and (who != "judge" or conflict(records.get(k, {})))
        )
        if not ids:
            return dict(remaining=0, judge=who == "judge")
        key = ids[0]
        row = tasks[key]
        return dict(
            judge=who == "judge",
            remaining=len(ids),
            key=key,
            q=row["q"],
            title=row["title"],
            source=json.loads(row["key"]),
            votes=records[key] if who == "judge" else None,
        )

    @app.post("/grade")
    def grade(choice: Grade, x_review: str = Header(default="")):
        who = role(x_review)
        if choice.key not in tasks:
            raise HTTPException(404, "记录不存在。")
        with closing(sqlite3.connect(folder / "grades.db")) as db, db:
            db.execute("begin immediate")
            v = votes(db).get(choice.key, {})
            if who == "judge" and not conflict(v):
                raise HTTPException(409, "仅裁决分歧记录。")
            if who in v and v[who] != (choice.grade, choice.evidence):
                raise HTTPException(409, "记录已评分。")
            db.execute(
                "insert or ignore into grades(task,role,grade,evidence) values(?,?,?,?)",
                (choice.key, who, choice.grade, choice.evidence),
            )
        return {"saved": True}

    @app.get("/stats")
    def stats(x_review: str = Header(default="")):
        if role(x_review) != "judge":
            raise HTTPException(403, "请使用裁决账号。")
        with closing(sqlite3.connect(folder / "grades.db")) as db:
            records = votes(db)
        return agreement(
            [
                (v["a"][0], v["b"][0])
                for k, v in records.items()
                if k in tasks and "a" in v and "b" in v
            ]
        )

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "serve", "export"])
    p.add_argument("--folder", type=Path, default=Path("data/processed/stage6/review"))
    p.add_argument("--index", type=Path, default=Path("data/processed/stage5/full.db"))
    p.add_argument("--matching", type=Path, default=Path("data/processed/stage6/matching"))
    p.add_argument("--queries", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.folder, args.index, args.matching, args.queries)
    elif args.action == "export":
        (args.folder / "human.json").write_text(json.dumps(export(args.folder)))
    else:
        import uvicorn

        uvicorn.run(
            create(args.folder, json.loads(os.environ["RANK_REVIEW_TOKENS"])),
            host="127.0.0.1",
            port=8010,
        )
