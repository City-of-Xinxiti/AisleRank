"""Versioned Elasticsearch snapshots. Run from the AisleRank directory."""

import argparse
import hashlib
import json
import re
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from fastapi import HTTPException

from aislerank.schemas.retrieval import Candidate


class Elastic:
    def __init__(self, url):
        self.url = str(url).rstrip("/")
        self.http = build_opener(ProxyHandler({}))

    def request(self, path, body=None, method="POST"):
        data = (
            body
            if isinstance(body, bytes)
            else json.dumps(body).encode()
            if body is not None
            else None
        )
        req = Request(
            self.url + "/" + path,
            data=data,
            method=method,
            headers={
                "Content-Type": "application/x-ndjson"
                if isinstance(body, bytes)
                else "application/json"
            },
        )
        with self.http.open(req, timeout=10) as response:
            return json.load(response)

    def fit(self, products):
        self.products = products
        digest = hashlib.sha256()
        for p in products:
            digest.update(p.model_dump_json().encode() + b"\n")
        self.name = "aislerank-v1-" + digest.hexdigest()[:16]

    def activate(self, name):
        if not re.fullmatch("aislerank-v1-[0-9a-f]{16}", name):
            raise ValueError(name)
        self.request(name + "/_count", method="GET")
        return self.request(
            "_aliases",
            {
                "actions": [
                    {
                        "remove": {
                            "index": "aislerank-v1-*",
                            "alias": "aisle-live",
                            "must_exist": False,
                        }
                    },
                    {"add": {"index": name, "alias": "aisle-live"}},
                ]
            },
        )

    def publish(self, previous=None):
        if previous is not None and previous.name == self.name:
            return self.activate(self.name)
        self.request(
            self.name,
            {
                "settings": {"number_of_replicas": 0},
                "mappings": {
                    "properties": {
                        "title": {"type": "text"},
                        "body": {"type": "text"},
                        "row": {"type": "integer"},
                    }
                },
            },
            method="PUT",
        )
        if previous:
            copied = self.request(
                "_reindex?refresh=true",
                {"source": {"index": previous.name}, "dest": {"index": self.name}},
            )
            if copied["failures"]:
                raise ValueError("Snapshot copy failed")
        count = max(len(self.products), len(previous.products) if previous else 0)
        for start in range(0, count, 500):
            lines = []
            for i in range(start, min(count, start + 500)):
                if i >= len(self.products):
                    lines.append(json.dumps({"delete": {"_id": str(i)}}))
                    continue
                p = self.products[i]
                if previous and i < len(previous.products) and p == previous.products[i]:
                    continue
                lines.extend(
                    [
                        json.dumps({"index": {"_id": str(i)}}),
                        json.dumps(
                            {
                                "row": i,
                                "title": p.title,
                                "body": " ".join(p.description + p.features),
                            }
                        ),
                    ]
                )
            if not lines:
                continue
            result = self.request(self.name + "/_bulk", ("\n".join(lines) + "\n").encode())
            if result["errors"]:
                raise ValueError("Index batch failed")
        self.request(self.name + "/_refresh")
        if self.request(self.name + "/_count", method="GET")["count"] != len(self.products):
            raise ValueError("Index count mismatch")
        self.activate(self.name)

    def search(self, query, top_k=10):
        params = {
            "query": {"multi_match": {"query": query, "fields": ["title^2", "body"]}},
            "size": 500,
            "sort": ["_score", {"row": "asc"}],
            "_source": False,
        }
        candidates = []
        try:
            while True:
                hits = self.request(self.name + "/_search", params)["hits"]["hits"]
                for hit in hits:
                    i = int(hit["_id"])
                    candidates.append(
                        Candidate(
                            product_id=self.products[i].product_id, row_index=i, score=hit["_score"]
                        )
                    )
                if len(hits) < 500 or top_k and len(candidates) >= top_k:
                    return candidates[:top_k]
                params["search_after"] = hits[-1]["sort"]
        except (HTTPError, URLError, TimeoutError) as exc:
            raise HTTPException(503, "搜索服务暂时不可用。") from exc


if __name__ == "__main__":
    from aislerank.config import Settings
    from aislerank.data.catalog import load_catalog

    cli = argparse.ArgumentParser()
    cli.add_argument("--activate")
    args = cli.parse_args()
    settings = Settings()
    client = Elastic(settings.elastic_url)
    if args.activate:
        print(client.activate(args.activate))
    else:
        paths = list(settings.catalog_paths)
        if settings.catalog_path:
            paths.append(settings.catalog_path)
        products = [p for path in paths for p in load_catalog(path)]
        if not products:
            cli.error("Configure a catalog")
        client.fit(products)
        client.publish()
        print(client.name)
