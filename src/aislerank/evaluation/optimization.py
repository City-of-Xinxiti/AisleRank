"""Check the pinned baseline and the second optimization experiments."""

import json

from aislerank.evaluation.catalog_compare import ROOT, read
from aislerank.evaluation.catalog_report import report


def assess(root=ROOT):
    def load(name):
        return json.loads((root / f"{name}.json").read_text(encoding="utf8"))

    baseline = load("comparison/comparison")
    current = load("speed/comparison")
    catalog = current["candidate"]["catalog"]
    rec = load("segments")
    if (
        any(
            data[arm]["catalog"] != catalog
            for arm in ("base", "candidate")
            for data in (baseline, current)
        )
        or rec["catalog"] != catalog
    ):
        raise ValueError("Catalog mismatch")
    old, new = [
        {r["q"]: r for r in read(root / folder / "runs.jsonl")}
        for folder in ("comparison", "speed")
    ]
    if set(old) != set(new) or len(new) != current["queries"]:
        raise ValueError("Query set mismatch")
    changed = {arm: sum(old[q][arm] != new[q][arm] for q in old) for arm in ("base", "candidate")}
    checks = {
        "parity": not any(changed.values()),
        "constraints": current["candidate"]["violations"] == 0,
        "mixed": current["candidate"]["mixed_p95_ms"] <= 300,
    }
    checks["chinese"] = checks["parity"] and report(root)["checks"]["relevance"]
    holdout = load("vector-holdout")
    for mode in ("recall100", "deep_recall100"):
        checks[mode] = all(row[mode] >= 0.98 for row in holdout.values())
    rank = load("group-rank")
    chosen = max(rank["dev"], key=lambda k: rank["dev"][k]["ndcg10"])
    test = rank["test"][chosen]
    checks["ranking"] = test["ndcg10"] >= 0.8 and test["ci95"][0] > 0
    for group in ("all", "single", "short", "long"):
        seg = rec["test"][group]
        checks["segment_" + group] = (
            seg["candidate"][0] >= max(0.0155, 1.1 * seg["base"][0])
            and seg["hit_delta_ci95"][0] > 0
        )
    checks["http"] = None
    if (root / "load-matrix.json").exists():
        http = load("load-matrix")["10"]
        checks["http"] = all(
            http[k]["p95_ms"] <= threshold and not http[k]["fallbacks"]
            for k, threshold in {"mixed": 300, "warm": 30, "repeat": 20}.items()
        )
    return dict(
        catalog=catalog, queries=len(new), changed=changed, ranker_by_dev=chosen, checks=checks
    )


if __name__ == "__main__":
    result = assess()
    print(result)
    (ROOT / "optimization.json").write_text(json.dumps(result, indent=2))
