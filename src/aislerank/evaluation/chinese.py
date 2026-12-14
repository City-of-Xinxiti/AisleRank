"""Generated Chinese regression groups and real catalog diagnostics."""

import json
import sqlite3
from collections import Counter

from sklearn.metrics import f1_score

from aislerank.evaluation.snapshot import OUT
from aislerank.retrieval.query import parse
from aislerank.retrieval.relations import classify, complete, relation

CASES = [
    ("吉他", "guitar", ""),
    ("吉它", "guitar", ""),
    ("电吉他", "guitar", ""),
    ("木吉他", "guitar", ""),
    ("吉他弦", "guitar", "guitar strings"),
    ("吉他品丝", "guitar", "guitar fretwire"),
    ("吉他支架", "guitar", "guitar stand"),
    ("麦克风", "microphone", ""),
    ("话筒", "microphone", ""),
    ("无线麦克风", "microphone", ""),
    ("麦克风支架", "microphone", "microphone stand"),
    ("话筒支架", "microphone", "microphone stand"),
    ("麦克风线", "microphone", "microphone cable"),
    ("咖啡机", "coffee maker", ""),
    ("咖啡滤纸", "coffee maker", "coffee filter"),
    ("咖啡机配件", "coffee maker", "coffee replacement"),
    ("洗面奶", "cleanser", ""),
    ("洁面乳", "cleanser", ""),
    ("洁面奶", "cleanser", ""),
    ("伤口清洁剂", "wound wash", ""),
]


def run():
    db = sqlite3.connect(OUT / "titles.db")
    records = []
    seen = {}
    for term, family, accessory in CASES:
        for prefix in ("", "我想买", "帮我找", "推荐一款", "请问有没有"):
            for suffix in ("", "必须便携", "不要求降噪", "不要黑色", "必须防水"):
                q = prefix + term + suffix
                intent = parse(q)
                t = classify(intent.query)
                records.append(
                    dict(
                        q=q,
                        source="template",
                        group=accessory or family,
                        expected=accessory or family,
                        actual=t.accessory or t.family,
                        required_ok=intent.required
                        == {"必须便携": ("portable",), "必须防水": ("waterproof",)}.get(suffix, ())
                        and intent.excluded == (("black",) if suffix == "不要黑色" else ()),
                    )
                )
        target = classify(parse(term).query)
        if target not in seen:
            titles = db.execute(
                "select title,parent,source,line from titles where titles match ? order by rank limit 100",
                (" OR ".join((accessory or family).split()),),
            ).fetchall()
            seen[target] = [
                (p, s, i, title) for title, p, s, i in titles if relation(target, title)[0]
            ]
    db.close()

    def dump(file, rows):
        (OUT / file).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8"
        )

    dump("queries.jsonl", records)
    dump(
        "review_queue.jsonl",
        [
            dict(group=t.accessory or t.family, record=r, label=None)
            for t, rows in seen.items()
            for r in rows[:10]
        ],
    )
    completions = [complete(term[:2], Counter(), 5) for term, _, _ in CASES]
    results = dict(
        generated=len(records),
        confirmed=0,
        template_macro_f1=f1_score(
            [x["expected"] for x in records], [x["actual"] for x in records], average="macro"
        ),
        constraint_errors=sum(not x["required_ok"] for x in records),
        prefix_hits=sum(term in c for (term, _, _), c in zip(CASES, completions, strict=True)),
        prefix_queries=len(CASES),
        eligible_top100={t.accessory or t.family: len(rows) for t, rows in seen.items()},
    )
    print(results)
    (OUT / "chinese.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
