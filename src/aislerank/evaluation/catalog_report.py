"""Summarize current catalog evidence without changing serving configuration."""

import json
from collections import Counter

from aislerank.evaluation.catalog_compare import ROOT, evaluate, read


def report(root=ROOT):
    folder = root / "comparison"
    comparison = json.loads((folder / "comparison.json").read_text())
    catalog = comparison["candidate"]["catalog"]
    runs = read(folder / "runs.jsonl")
    labels = {
        (r["q"], r["key"]): r["grade"]
        for r in read(folder / "labels.jsonl")
        if r["catalog"] == catalog
    }
    metrics = evaluate(runs, labels)
    audit = read(folder / "pool.jsonl")
    remaining = sum(1 for r in audit if r["split"] == "test" and (r["q"], r["key"]) not in labels)
    ranks = json.loads((root / "catalog-ltr.json").read_text())["test"]
    rec = json.loads((root / "fusion-holdout.json").read_text())["all"]
    vector_root = root.parent / "vectors" / catalog
    vectors = {}
    for name in ("bge-small-en-v1.5", "multilingual"):
        path = vector_root / name
        data = json.loads((path / "validation.json").read_text())
        vectors[name] = dict(
            count=data["count"],
            ivf_bytes=(path / "ivf.faiss").stat().st_size,
            encoder_cosine=data["cosine_mean"],
            recall100=data["probe_recall"][str(data["nprobe"])],
        )
    channels = json.loads((folder / "channels.json").read_text(encoding="utf8"))
    unique = Counter()
    for c in channels:
        unique[c["channel"]] += c["unique_candidates"]
    checks = dict(
        index=all(
            v["recall100"] >= 0.98
            and v["count"] == json.loads((vector_root / "title.json").read_text())["count"]
            for v in vectors.values()
        ),
        hard_filters=comparison["candidate"]["violations"] == 0,
        relevance=remaining == 0
        and bool(metrics["complete_positive_queries"])
        and all(
            metrics[k]["candidate"] >= 1.05 * metrics[k]["base"] and metrics[k]["delta_ci95"][0] > 0
            for k in ("ndcg10", "pooled_recall100")
        ),
        esci_ltr=ranks["delta_ci95"][0] > 0,
        recommendation=rec["fusion_hit10"] >= 1.1 * rec["neighbor_hit10"]
        and rec["fusion_delta_ci95"][0] > 0,
    )
    return dict(
        catalog=catalog,
        queries=len(runs),
        pool=len(audit),
        unjudged_test_pairs=remaining,
        metrics=metrics,
        channel_exclusive_candidates=unique,
        vectors=vectors,
        checks=checks,
    )


if __name__ == "__main__":
    result = report()
    print(result)
    (ROOT / "catalog-report.json").write_text(json.dumps(result, indent=2))
