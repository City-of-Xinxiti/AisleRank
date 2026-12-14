"""Local blinded review queue grouped by normalized intent, constraints and source."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from aislerank.evaluation.catalog_compare import ROOT, read, read_catalog
from aislerank.retrieval.query import parse


class Choice(BaseModel):
    index: int = Field(ge=0)
    grade: int = Field(ge=0, le=3, strict=True)


def create_review(folder):
    catalog = read_catalog(folder)
    groups = defaultdict(list)
    weights = {}
    splits = {}
    seen = {}
    lock = Lock()
    path = folder / "labels.jsonl"
    app = FastAPI(docs_url=None, redoc_url=None)
    normalize = lru_cache(None)(parse)
    for run in read(folder / "runs.jsonl"):
        a, b = ({k: i + 1 for i, k in enumerate(run[name])} for name in ("base", "candidate"))
        for k in a.keys() | b.keys():
            weights[run["q"], k] = abs(1 / a.get(k, 200) - 1 / b.get(k, 200))
    for r in read(folder / "pool.jsonl"):
        if r["catalog"] != catalog:
            raise ValueError("Catalog mismatch")
        key = (normalize(r["q"]), r["key"])
        groups[key].append(r)
        splits[key] = r["split"]
    for r in read(path):
        if r["catalog"] == catalog:
            pair = (r["q"], r["key"])
            if seen.setdefault(pair, r["grade"]) != r["grade"]:
                raise ValueError("Conflicting grades")

    def grades(key):
        return {seen[r["q"], r["key"]] for r in groups[key] if (r["q"], r["key"]) in seen}

    # Fit uncertainty on reviewed training records. Queue disagreement remains visible in the priority.
    uncertainty = {}
    eligible = [k for k in groups if splits[k] == "train" and grades(k)]
    if len(eligible) >= 30 and len({max(grades(k)) >= 2 for k in eligible}) > 1:
        from sklearn.linear_model import LogisticRegression

        from aislerank.ranking.catalog_rank import features

        def vector(k):
            return features(k[0].query, groups[k][0]["title"], 0.0)

        model = LogisticRegression(max_iter=300).fit(
            [vector(k) for k in eligible], [max(grades(k)) >= 2 for k in eligible]
        )
        unseen = [k for k in groups if splits[k] == "train" and not grades(k)]
        if unseen:
            uncertainty = dict(
                zip(
                    unseen,
                    1 - abs(2 * model.predict_proba([vector(k) for k in unseen])[:, 1] - 1),
                    strict=True,
                )
            )

    def priority(key):
        return -max(weights[r["q"], r["key"]] for r in groups[key]) - 0.25 * uncertainty.get(key, 0)

    keys = list(groups)
    indexes = {
        split: sorted(
            [i for i, k in enumerate(keys) if splits[k] == split], key=lambda i: priority(keys[i])
        )
        for split in ("train", "dev", "test")
    }
    completed = set()
    for i, key in enumerate(keys):
        if len(grades(key)) > 1:
            raise ValueError("Conflicting grades for equivalent queries")
        if all((r["q"], r["key"]) in seen for r in groups[key]):
            completed.add(i)

    @app.get("/", response_class=HTMLResponse)
    def ui():
        return Path(__file__).with_name("review.html").read_text(encoding="utf8")

    @app.get("/next")
    def next_record(split: str = "test", after: int = -1):
        if split not in indexes:
            raise HTTPException(422, "请选择数据集")
        with lock:
            ids = indexes[split]
            remaining = [i for i in ids if i not in completed]
            result = dict(total=len(ids), remaining=len(remaining))
            if remaining:
                i = (
                    remaining[(remaining.index(after) + 1) % len(remaining)]
                    if after in remaining
                    else remaining[0]
                )
                rows = groups[keys[i]]
                result.update(
                    index=i,
                    queries=[r["q"] for r in rows],
                    title=rows[0]["title"],
                    source=json.loads(rows[0]["key"]),
                )
            return result

    @app.post("/grade")
    def grade(choice: Choice):
        with lock:
            if choice.index >= len(keys):
                raise HTTPException(404, "记录不存在")
            key = keys[choice.index]
            if grades(key) - {choice.grade}:
                raise HTTPException(409, "记录已有不同等级，请复核")
            with path.open("a", encoding="utf8") as f:
                for row in groups[key]:
                    pair = (row["q"], row["key"])
                    if pair not in seen:
                        print(
                            json.dumps(dict(row, grade=choice.grade), ensure_ascii=False),
                            file=f,
                            flush=True,
                        )
                        seen[pair] = choice.grade
            completed.add(choice.index)
        return {"saved": True}

    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "comparison")
    uvicorn.run(create_review(parser.parse_args().out), host="127.0.0.1", port=8010)
