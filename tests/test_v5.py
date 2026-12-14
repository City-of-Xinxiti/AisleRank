import hashlib
import hmac
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from aislerank.api.identity import authenticate
from aislerank.ranking.pipeline import diversify, fuse, rank_features
from aislerank.services.online import Online
from aislerank.services.rollout import eligible, evaluate


def test_channel_votes_and_tie_order():
    assert fuse({"es": {3: 9, 5: 1}, "tower": {5: 1}}) == {3: 1, 5: 1 + 60 / 61}
    head = [(1, (1, "a", "Same Title")), (0.9, (2, "b", "same  TITLE")), (0.8, (3, "a", "Other"))]
    assert diversify(head, None) == [head[0], head[2], head[1]]
    assert diversify(head, "a") == head
    assert rank_features("mic", "USB mic", None, None) == (1, 1, 0.5, 0, 0)


def test_signed_body_and_expiration():
    import asyncio

    key = "g" * 32
    stamp = str(int(time.time()))
    scope = dict(
        type="http",
        raw_path=b"/v1/events",
        query_string=b"",
        method="POST",
        app=SimpleNamespace(state=SimpleNamespace(settings=SimpleNamespace(gateway_secret=key))),
    )

    async def attempt(ts, body):
        msg = "\n".join(
            ["POST", "/v1/events", "", "alice", ts, "id", "", hashlib.sha256(b"{}").hexdigest()]
        )
        sig = hmac.digest(key.encode(), msg.encode(), "sha256").hex()
        headers = {
            "x-aisle-time": ts,
            "x-aisle-user": "alice",
            "x-gateway-request-id": "id",
            "x-aisle-signature": sig,
        }

        async def receive():
            return {"type": "http.request", "body": body}

        req = Request(
            dict(scope, headers=[(k.encode(), v.encode()) for k, v in headers.items()]), receive
        )
        await authenticate(req)
        assert req.state.visitor == "alice"

    asyncio.run(attempt(stamp, b"{}"))
    for args in [(stamp, b"[]"), ("0", b"{}")]:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(attempt(*args))
        assert exc.value.status_code == 401


def test_breaker_and_invalid_scores(monkeypatch):
    service = Online("http://localhost")
    hits = []

    def fail(*a, **kw):
        hits.append(1)
        raise OSError

    monkeypatch.setattr(service.http, "open", fail)
    for _ in range(5):
        assert service.activity("guest") is None
    assert len(hits) == 3
    monkeypatch.setattr(
        service, "post", lambda *args: dict(outputs=[dict(data=[float("nan")], shape=[1, 1])])
    )
    with pytest.raises(ValueError, match="Invalid inference"):
        service.infer("rank_cross", q=np.zeros((1, 8)))


def test_quality_gate():
    pool = dict(
        catalog="c",
        source="independent_human",
        grades={str(i): {"3": "a", "1": "b"} for i in range(30)},
    )

    def search(name, q):
        return dict(
            catalog_id="c",
            strategy=name,
            items=[dict(product_id=p) for p in ("ba" if name == "base" else "ab")],
        ), 120

    report = evaluate(pool, search)
    assert eligible(report)
    assert not eligible(dict(report, source="llm_title_judgments"))
    for key, value in [("unjudged", 1), ("p95_ms", 301), ("recall", 0.5), ("ndcg", 0)]:
        assert not eligible(dict(report, candidate=dict(report["candidate"], **{key: value})))


def test_hourly_activity_uses_latest_bucket(monkeypatch):
    from datetime import UTC, datetime, timedelta

    service = Online("http://localhost")

    def activity(ts):
        rows = [
            dict(values=[n], statuses=["PRESENT"], event_timestamps=[ts.isoformat()])
            for n in (2, 5)
        ]
        monkeypatch.setattr(
            service,
            "post",
            lambda *args: dict(
                metadata=dict(feature_names=["clicks", "impressions"]), results=rows
            ),
        )
        return service.activity("guest")

    now = datetime.now(UTC)
    assert activity(now) == 0.4
    assert activity(now - timedelta(hours=1)) is None
    assert activity(now + timedelta(hours=1)) is None
