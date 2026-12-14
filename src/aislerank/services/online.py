"""Bounded inference and feature clients for candidate strategies."""

import json
from datetime import UTC, datetime
from threading import Lock
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np


class Online:
    def __init__(self, url, timeout=0.2):
        self.url = url.rstrip("/")
        self.http = build_opener(ProxyHandler({}))
        self.timeout = timeout
        self.lock = Lock()
        self.failures = 0
        self.retry = 0

    def post(self, path, data):
        with self.lock:
            if monotonic() < self.retry:
                raise TimeoutError("Circuit open")
            if self.retry:
                self.retry = monotonic() + 5
        req = Request(
            self.url + path,
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.http.open(req, timeout=self.timeout) as response:
                result = json.load(response)
        except (ValueError, OSError) as exc:
            with self.lock:
                self.failures += 1
                if self.failures >= 3:
                    self.retry = monotonic() + 5
            raise TimeoutError("Upstream unavailable") from exc
        with self.lock:
            self.failures = self.retry = 0
        return result

    def infer(self, model, **inputs):
        payload = [
            dict(name=k, datatype="INT64", shape=list(v.shape), data=v.ravel().tolist())
            for k, v in inputs.items()
        ]
        out = self.post(f"/v2/models/{model}/versions/1/infer", {"inputs": payload})["outputs"][0]
        scores = np.asarray(out["data"], dtype=np.float32).reshape(out["shape"])
        if (
            scores.shape != (len(inputs["q"]), 64 if model == "rank_query" else 1)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Invalid inference")
        return scores

    def activity(self, user):
        try:
            result = self.post(
                "/get-online-features",
                {
                    "features": ["rank_hourly:clicks", "rank_hourly:impressions"],
                    "entities": {"user_id": [user]},
                },
            )
            counts = dict(zip(result["metadata"]["feature_names"], result["results"], strict=True))
            for feature in ("clicks", "impressions"):
                row = counts[feature]
                if row["statuses"][0] != "PRESENT":
                    return None
                timestamp = datetime.fromisoformat(row["event_timestamps"][0])
                now = datetime.now(UTC)
                if not now.replace(minute=0, second=0, microsecond=0) <= timestamp <= now:
                    return None
            clicks, shows = (int(counts[k]["values"][0]) for k in ("clicks", "impressions"))
            return min(1, max(0, clicks / max(1, shows)))
        except (OSError, TypeError, ValueError, KeyError, IndexError):
            return None

    def lexical(self, catalog, q):
        result = self.post(
            f"/rank-v5-{catalog}/_search",
            {
                "size": 300,
                "_source": False,
                "sort": ["_score", {"row": "asc"}],
                "query": {
                    "multi_match": {"query": q, "fields": ["title^6", "details"], "operator": "and"}
                },
            },
        )
        return {int(r["_id"]): r["_score"] for r in result["hits"]["hits"]}
