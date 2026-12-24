"""Load aggregate evaluation results or trusted, request-attributed USD order lines."""

import argparse
import json
import math
import os
from pathlib import Path

from sqlalchemy import text

from aislerank.data.shared import connect


def scalars(data, prefix=""):
    for name, value in data.items():
        if isinstance(value, dict):
            yield from scalars(value, prefix + name + ".")
        elif type(value) in (int, float) and math.isfinite(value):
            yield prefix + name, value


def ingest(db, data, surface, version="", category=""):
    if surface == "orders":
        for row in data:
            if not db.execute(
                text("""insert into attributed_orders(order_id,request,position,paid,cents)
            select :order_id,:request,:position,cast(:paid as timestamptz),:cents
            where exists(select from commerce_metrics where id=:request and actor is not null)
            on conflict do nothing returning order_id"""),
                row,
            ).scalar():
                continue
        return
    if surface == "agent" and "tasks" in data:
        data = {"task_completion": data["tasks"]["all"]["rate"], "p95_ms": data.get("p95_ms")}
    if "rates" in data:
        data = {**data["rates"], "false_positive_rate": data["false_positive_rate"]}
    if not version:
        raise ValueError("Version required")
    for metric, value in scalars(data):
        db.execute(
            text("""insert into offline_metrics(surface,version,category,metric,value)
            values(:s,:v,:c,:m,:n) on conflict(surface,version,category,metric) do update set value=excluded.value,created=now()"""),
            dict(s=surface, v=version, c=category, m=metric, n=value),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "surface", choices=["search", "recommendation", "agent", "safety", "orders"]
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--version", default="")
    parser.add_argument("--category", default="")
    args = parser.parse_args()
    with connect(os.environ["RANK_POSTGRES_DSN"]).begin() as db:
        ingest(db, json.loads(args.file.read_text()), args.surface, args.version, args.category)
