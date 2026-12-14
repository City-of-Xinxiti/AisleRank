"""Blind pooled judgments and concurrent replay against two FastAPI instances."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.evaluation.catalog_live import QUERIES
from aislerank.evaluation.metrics import ndcg_at_k, recall_at_k
from aislerank.main import create_app
from aislerank.ranking.catalog_rank import bootstrap
from aislerank.retrieval.query import accepts, parse
from aislerank.schemas.catalog import Product

ROOT = Path("data/processed/v4")


def read(path):
    return (
        [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        if path.exists()
        else []
    )


def evaluate(runs, labels):
    completed = []
    for entry in runs:
        if entry.get("split") != "test":
            continue
        q = entry["q"]
        pool = set(entry["base"] + entry["candidate"])
        grades = {p: labels.get((q, p)) for p in pool}
        if not pool or any(v not in (0, 1, 2, 3) for v in grades.values()):
            continue
        relevant = {p for p, v in grades.items() if v >= 2}
        if relevant:
            completed.append(
                [
                    [ndcg_at_k(entry[k], grades), recall_at_k(entry[k], relevant, 100)]
                    for k in ("base", "candidate")
                ]
            )
    result = {"complete_positive_queries": len(completed)}
    if completed:
        values = np.asarray(completed)
        for i, name in enumerate(("ndcg10", "pooled_recall100")):
            a, b = values[:, :, i].T
            result[name] = dict(base=a.mean(), candidate=b.mean(), delta_ci95=bootstrap(b - a))
    return result


def compare(folder, ltr, cross, towers):
    folder.mkdir(exist_ok=True, parents=True)
    rows = read(ROOT / "queries.jsonl")
    qs = list(
        dict.fromkeys(
            [
                *QUERIES,
                "初学者木吉他",
                "播客麦克风必须无线",
                "敏感肌温和洗面奶",
                "索尼耳机必须降噪",
                "咖啡机必须蓝牙",
                "手冲咖啡过滤纸",
                *[r["q"] for r in rows],
            ]
        )
    )

    def split(q):
        intent = parse(q)
        key = intent.query
        bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10
        return "train" if bucket < 6 else "dev" if bucket < 8 else "test"

    runs = {q: dict(q=q, split=split(q)) for q in qs}
    records = {}
    report = {}
    for arm in ("base", "candidate"):
        options = {}
        if arm == "candidate":
            options = dict(
                semantic_timeout_ms=10000,
                tower_path=Path("data/processed/esci/towers.pt") if towers else None,
                vector_root=Path("data/processed/vectors"),
                encoder_root=Path("data/raw"),
                ranker_path=ROOT / "catalog-ltr.txt" if ltr else None,
                neural_dir=Path("data/processed/esci") if cross else None,
            )
        settings = Settings(
            _env_file=None,
            engine="indexed",
            index_path=ROOT / "catalog-v2.db",
            log_level="ERROR",
            **options,
        )
        with TestClient(create_app(settings)) as client:

            def get(q, page=1, k=10, client=client):
                response = client.get("/v1/products/search", params=dict(q=q, page=page, top_k=k))
                response.raise_for_status()
                return response.json()

            def timed(q, get=get):
                before = perf_counter()
                get(q)
                return (perf_counter() - before) * 1000

            get("吉他")
            with ThreadPoolExecutor(10) as executor:
                cold = list(executor.map(timed, qs[:100]))
                for q in QUERIES[:10]:
                    get(q)
                warm = list(executor.map(timed, list(QUERIES[:10]) * 10))
            stats = dict(
                concurrency=10,
                mixed_p95_ms=float(np.percentile(cold, 95)),
                repeat_p95_ms=float(np.percentile(warm, 95)),
                cards=0,
                violations=0,
                empty=0,
            )
            report[arm] = stats
            for q in qs:
                intent = parse(q)
                first = get(q, 1, 50)
                if (first.get("page_strategy") or "").endswith(".fallback"):
                    raise RuntimeError("Candidate unavailable")
                items = first["items"]
                if first["has_more"]:
                    items += get(q, 2, 50)["items"]
                stats["empty"] += int(not items)
                keys = []
                for p in items:
                    item = Product.model_validate(p)
                    source = item.source
                    key = json.dumps(
                        [item.product_id, source.dataset, source.record_id], ensure_ascii=False
                    )
                    keys.append(key)
                    records[q, key] = item.title
                    stats["cards"] += 1
                    stats["violations"] += int(not accepts(item, intent))
                if len(keys) != len(set(keys)):
                    raise ValueError("Repeated source row across pages")
                runs[q][arm] = keys
                stats["catalog"] = first["catalog_id"]
            if arm == "candidate":
                index = client.app.state.service._retriever
                audit = []
                for q in QUERIES:
                    intent = parse(q)
                    _, votes, channels = index.vectors.lookup(intent.query, q)
                    for name, hits in channels.items():
                        others = set().union(*(set(h) for n, h in channels.items() if n != name))
                        audit.append(
                            dict(
                                query=q,
                                channel=name,
                                count=len(hits),
                                unique_candidates=len(set(hits) - others),
                                top=[
                                    dict(
                                        row=key,
                                        rank=rank,
                                        score=value,
                                        fusion=votes[key],
                                        parent=index[key].product_id,
                                    )
                                    for rank, (key, value) in enumerate(list(hits.items())[:10], 1)
                                ],
                            )
                        )
                (folder / "channels.json").write_text(
                    json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf8"
                )
            print(arm, stats, flush=True)
    if report["base"]["catalog"] != report["candidate"]["catalog"]:
        raise ValueError("Catalog mismatch")
    catalog = report["base"]["catalog"]
    labels = {
        (r["q"], r["key"]): r["grade"]
        for r in read(folder / "labels.jsonl")
        if r["catalog"] == catalog
    }
    queue = [
        dict(catalog=catalog, q=q, split=runs[q]["split"], key=k, title=t, grade=labels.get((q, k)))
        for (q, k), t in sorted(records.items())
    ]
    for name, data in [("pool", queue), ("runs", runs.values())]:
        (folder / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf8"
        )
    report.update(
        queries=len(qs),
        pool=len(queue),
        towers=towers,
        ltr=ltr,
        cross=cross,
        judgments=evaluate(runs.values(), labels),
    )
    (folder / "comparison.json").write_text(json.dumps(report, indent=2))


def label(folder):
    path = folder / "labels.jsonl"
    done = {(r["catalog"], r["q"], r["key"]) for r in read(path)}
    with path.open("a", encoding="utf8") as f:
        for entry in read(folder / "pool.jsonl"):
            if (entry["catalog"], entry["q"], entry["key"]) in done:
                continue
            print(entry["q"], entry["title"], entry["key"])
            value = input("0 无关  1 弱相关  2 相关  3 完全符合  Enter 跳过  q 保存退出 > ")
            if value == "q":
                break
            if value in ("0", "1", "2", "3"):
                entry["grade"] = int(value)
                print(json.dumps(entry, ensure_ascii=False), file=f, flush=True)
    catalog = read_catalog(folder)
    labels = {(r["q"], r["key"]): r["grade"] for r in read(path) if r["catalog"] == catalog}
    result = evaluate(read(folder / "runs.jsonl"), labels)
    (folder / "judgments.json").write_text(json.dumps(result, indent=2))
    print(result)


def read_catalog(folder):
    return json.loads((folder / "comparison.json").read_text())["base"]["catalog"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", action="store_true")
    parser.add_argument("--towers", action="store_true")
    parser.add_argument("--ltr", action="store_true")
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "comparison")
    args = parser.parse_args()
    if args.label:
        label(args.out)
    else:
        compare(args.out, args.ltr, args.cross, args.towers)
