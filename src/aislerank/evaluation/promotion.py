"""Signed, read-only comparison for an explicit search promotion."""

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx

from aislerank.evaluation.blind import verify
from aislerank.services.rollout import eligible, evaluate


def compare(client, pool):
    def search(name, q):
        url = os.environ[f"RANK_{name.upper()}_URL"].rstrip("/")
        req = client.build_request("GET", url + "/v1/products/search", params=dict(q=q, top_k=10))
        rid = uuid4().hex
        ts = str(int(time.time()))
        user = "sim-release"
        msg = "\n".join(
            [
                "GET",
                "/v1/products/search",
                req.url.query.decode(),
                user,
                ts,
                rid,
                "1",
                hashlib.sha256(b"").hexdigest(),
            ]
        )
        req.headers.update(
            {
                "X-Rank-Shadow": "1",
                "X-Aisle-Time": ts,
                "X-Aisle-User": user,
                "X-Gateway-Request-ID": rid,
                "X-Aisle-Signature": hmac.digest(
                    os.environ["RANK_GATEWAY_SECRET"].encode(), msg.encode(), "sha256"
                ).hex(),
            }
        )
        start = time.perf_counter()
        result = client.send(req).raise_for_status().json()
        return result, (time.perf_counter() - start) * 1000

    return evaluate(verify(pool), search)


if __name__ == "__main__":
    with httpx.Client(timeout=10, trust_env=False) as client:
        pool = client.get(os.environ["RANK_JUDGMENTS_URL"]).raise_for_status().json()
        report = compare(client, pool)
    out = json.dumps(report, indent=2)
    print(out)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        Path(path).write_text("### 搜索质量评估\n\n    " + out.replace("\n", "\n    "))
    if not eligible(report):
        raise SystemExit("Search quality gate failed")
