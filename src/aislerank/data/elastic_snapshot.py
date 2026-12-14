"""Build and verify a row-aligned Elasticsearch index for an immutable catalog."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError

from aislerank.retrieval.elastic import Elastic


def publish(path, url, previous=None):
    client = Elastic(url)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        catalog, n = db.execute("select catalog,records from manifest").fetchone()
        name = "rank-v5-" + catalog
        try:
            client.request(name, method="GET")
        except HTTPError as exc:
            if exc.code != 404:
                raise
            client.request(
                name,
                {
                    "settings": {"number_of_replicas": 0, "refresh_interval": "-1"},
                    "mappings": {
                        "properties": {
                            "row": {"type": "integer"},
                            "source": {"type": "keyword"},
                            "line": {"type": "keyword"},
                            "title": {"type": "text"},
                            "details": {"type": "text"},
                        }
                    },
                },
                method="PUT",
            )
            if previous:
                import re

                if not re.fullmatch("rank-v5-[0-9a-f]{20}", previous) or previous == name:
                    raise ValueError(previous) from exc
                result = client.request(
                    "_reindex?refresh=true",
                    {
                        "source": {"index": previous, "query": {"range": {"row": {"lte": n}}}},
                        "dest": {"index": name},
                    },
                )
                if result["failures"]:
                    raise RuntimeError("Reindex failed") from exc
        cursor = db.execute(
            "select d.id,d.source,d.line,d.title,w.body from docs d join payload w on d.id=w.id order by d.id"
        )
        while batch := cursor.fetchmany(1000):
            lines = []
            for key, source, line, title, body in batch:
                p = json.loads(body)
                details = " ".join([*p["features"], *p["description"]])[:1800]
                lines.append(json.dumps({"update": {"_id": str(key)}}))
                lines.append(
                    json.dumps(
                        dict(
                            doc_as_upsert=True,
                            doc=dict(
                                row=key, source=source, line=line, title=title, details=details
                            ),
                        ),
                        ensure_ascii=False,
                    )
                )
            if client.request(name + "/_bulk", ("\n".join(lines) + "\n").encode())["errors"]:
                raise RuntimeError(f"Bulk error at {batch[0][0]}")
            if batch[-1][0] % 50000 == 0:
                print(batch[-1][0], flush=True)
        client.request(name + "/_settings", {"index": {"refresh_interval": "1s"}}, method="PUT")
        client.request(name + "/_refresh")
        if client.request(name + "/_count", method="GET")["count"] != n:
            raise ValueError("Count mismatch")
        rows = db.execute("select id,source,line from docs order by id")
        last = 0
        while chunk := rows.fetchmany(4000):
            hits = client.request(
                name + "/_search",
                {
                    "sort": [{"row": "asc"}],
                    "search_after": [last],
                    "size": len(chunk),
                    "_source": ["row", "source", "line"],
                },
            )["hits"]["hits"]
            if [
                (x["_source"]["row"], x["_source"]["source"], x["_source"]["line"]) for x in hits
            ] != chunk:
                raise ValueError(f"Source mismatch after {last}")
            last = chunk[-1][0]
        client.request(
            "_aliases",
            {
                "actions": [
                    {
                        "remove": {
                            "index": "rank-v5-*",
                            "alias": "rank-v5-live",
                            "must_exist": False,
                        }
                    },
                    {"add": {"index": name, "alias": "rank-v5-live"}},
                ]
            },
        )
        print(name, n, last)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:19200")
    parser.add_argument("--previous")
    publish(**vars(parser.parse_args()))
