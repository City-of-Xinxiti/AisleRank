"""Evaluate candidate and baseline on the same judged pool."""

from statistics import mean

import numpy as np

from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k


def evaluate(pool, search):
    results = {name: [] for name in ("base", "candidate")}
    snapshots = {}
    for q, groups in pool["grades"].items():
        typed = pool.get("format") == 2
        grades = {p: int(g) for g, ids in groups.items() for p in (ids if typed else ids.split())}
        relevant = {p for p, g in grades.items() if g >= 2}
        if not relevant:
            raise ValueError("Missing positive labels")
        for name, rows in results.items():
            data, ms = search(name, q)
            snapshot = data["catalog_id"] + "." + data["strategy"]
            if (
                data["catalog_id"] != pool["catalog"]
                or snapshot.endswith(".fallback")
                or snapshots.setdefault(name, snapshot) != snapshot
            ):
                raise ValueError("Search snapshot changed")
            if typed:
                from aislerank.evaluation.blind import item_key

                ids = [item_key(p) for p in data["items"][:10]]
                if not ids or len(set(ids)) != len(ids):
                    raise ValueError("Missing or duplicate results")
            else:
                ids = [p["product_id"] for p in data["items"]][:10]
            rows.append(
                (
                    ndcg_at_k(ids, grades),
                    recall_at_k(ids, relevant),
                    ms,
                    len(set(ids) - grades.keys()),
                )
            )
    report = dict(source=pool["source"], queries=len(pool["grades"]))
    for name, rows in results.items():
        report[name] = dict(
            snapshot=snapshots[name],
            ndcg=mean(r[0] for r in rows),
            recall=mean(r[1] for r in rows),
            p95_ms=float(np.percentile([r[2] for r in rows], 95)),
            unjudged=sum(r[3] for r in rows),
        )
    return report


def eligible(report):
    a, b = report["base"], report["candidate"]
    return (
        report["source"] == "independent_human"
        and report["queries"] >= 30
        and a["snapshot"] != b["snapshot"]
        and a["unjudged"] == b["unjudged"] == 0
        and b["ndcg"] > a["ndcg"]
        and b["recall"] >= a["recall"]
        and 0 < b["p95_ms"] <= 300
    )
