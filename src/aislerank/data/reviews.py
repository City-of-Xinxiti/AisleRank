"""Build the review event snapshot for a selected catalog."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from aislerank.data.catalog import load_catalog


def build(catalog: Path, reviews: Path, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".part")
    with temp.open("w", encoding="utf8") as target:
        for meta in sorted(catalog.glob("meta_*.jsonl")):
            ids = {p.product_id for p in load_catalog(meta)}
            src = reviews / meta.name.removeprefix("meta_")
            with src.open(encoding="utf8") as rows:
                for line, raw in enumerate(rows, 1):
                    x = json.loads(raw)
                    if x.get("parent_asin") not in ids or not x.get("user_id"):
                        continue
                    event = dict(
                        user_id=sha256(x["user_id"].encode()).hexdigest(),
                        product_id=x["parent_asin"],
                        asin=x.get("asin"),
                        rating=x.get("rating"),
                        timestamp=x["timestamp"],
                        source=src.name,
                        record_id=line,
                    )
                    print(json.dumps(event), file=target)
    temp.replace(output)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--catalog", type=Path, default=Path("data/processed/search_sample"))
    args.add_argument("--reviews", type=Path, default=Path("data/raw/amazon_reviews_2023/reviews"))
    args.add_argument(
        "--output", type=Path, default=Path("data/processed/search_sample/events.jsonl")
    )
    build(**vars(args.parse_args()))
