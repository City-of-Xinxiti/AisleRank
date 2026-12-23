"""Opt-in request-local search and recommendation diagnostics."""

import argparse
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter

active = ContextVar("rank_trace", default=None)


@contextmanager
def capture():
    report = {"stages": [], "excluded": {}}
    token = active.set(report)
    report["start"] = perf_counter()
    try:
        yield report
    finally:
        active.reset(token)
        report.pop("start")
        previous = set()
        for s in report["stages"]:
            ids = {str(x["row"]) for x in s["items"]}
            if s["stage"] in ("budget", "filters", "group", "page", "filtered_posting"):
                for key in previous - ids:
                    report["excluded"].setdefault(key, s["stage"])
            previous = ids
        total = sum(s["ms"] for s in report["stages"])
        for s in report["stages"]:
            s["share"] = round(s["ms"] / total, 4) if total else 0


def exclude(c, why):
    if (r := active.get()) is not None:
        r["excluded"][str(c.row_index)] = why


def stage(name, items=(), **details):
    r = active.get()
    if r is None:
        return
    ms = (perf_counter() - r["start"]) * 1000
    rows = []
    for rank, c in enumerate(items, 1):
        if isinstance(c, tuple) and not hasattr(c, "row_index"):
            score, row = c
            index, parent = row[:2]
        elif isinstance(c, str):
            index = parent = c
            score = None
        else:
            index, parent, score = c.row_index, c.product_id, c.score
        rows.append(
            dict(
                rank=rank,
                row=int(index) if not isinstance(index, str) else index,
                product=parent,
                score=None if score is None else float(score),
            )
        )
    r["stages"].append(dict(stage=name, count=len(rows), ms=round(ms, 4), items=rows, **details))
    r["start"] = perf_counter()


def explain(report, pid):
    path = []
    for s in report["stages"]:
        matches = [
            dict(
                row=x["row"],
                rank=x["rank"],
                score=x["score"],
                reason=report["excluded"].get(str(x["row"])),
            )
            for x in s["items"]
            if x["product"] == pid
        ]
        if matches:
            path.append((s["stage"], matches))
    return path or [("no_candidate", [])]


def main():
    from aislerank.config import Settings
    from aislerank.schemas.catalog import SearchRequest
    from aislerank.services.products import ProductService

    p = argparse.ArgumentParser()
    p.add_argument("queries", nargs="+")
    p.add_argument("--product")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    service = ProductService(Settings())
    service._ensure_loaded()
    reports = []
    lines = ["|Query|Stage|Candidates|ms|Share|", "|---|---|---:|---:|---:|"]
    for q in args.queries:
        with capture() as r:
            result = service._search(SearchRequest(query=q))
        r.update(query=q, catalog=result.catalog_id, strategy=result.strategy)
        if args.product:
            r["path"] = explain(r, args.product)
        reports.append(r)
        for s in r["stages"]:
            lines.append(f"|{q}|{s['stage']}|{s['count']}|{s['ms']}|{s['share']:.1%}|")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.with_suffix(".json").write_text(json.dumps(reports, ensure_ascii=False))
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    from aislerank.evaluation.funnel import main as run

    run()
