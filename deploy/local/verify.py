"""Exercise signed Rank replicas, attribution, shared state, Feast and Triton."""

import hashlib
import hmac
import time
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
import torch

from aislerank.ranking.encoders import CrossEncoder, Towers, encode
from aislerank.services.online import Online

ROOT = Path(__file__).resolve().parents[3]
KEY = (ROOT / ".tools/rank-local/gateway.secret").read_bytes()
client = httpx.Client(trust_env=False, timeout=10)


def send(port, user, path, shadow="", **kw):
    req = client.build_request(
        "POST" if "json" in kw else "GET", f"http://127.0.0.1:{port}/v1/" + path, **kw
    )
    ts = str(int(time.time()))
    rid = uuid4().hex
    msg = "\n".join(
        [
            req.method,
            "/v1/" + path,
            req.url.query.decode(),
            user,
            ts,
            rid,
            shadow,
            hashlib.sha256(req.content).hexdigest(),
        ]
    )
    req.headers.update(
        {
            "X-Rank-Shadow": shadow,
            "X-Aisle-Time": ts,
            "X-Aisle-User": user,
            "X-Gateway-Request-ID": rid,
            "X-Aisle-Signature": hmac.digest(KEY, msg.encode(), "sha256").hex(),
        }
    )
    return client.send(req)


def parity():
    online = Online("http://127.0.0.1:8100", 2)
    q = torch.tensor([encode(t, 8) for t in ("guitar", "microphone", "cleanser")])
    d = torch.tensor(
        [encode(t, 20) for t in ("electric guitar", "wireless microphone", "cleanser")]
    )
    for model, name, file in [
        (Towers(), "rank_query", "towers.pt"),
        (CrossEncoder(), "rank_cross", "cross.pt"),
    ]:
        model.load_state_dict(
            torch.load(ROOT / "data/processed/esci" / file, map_location="cpu", weights_only=True)
        )
        model.eval()
        with torch.no_grad():
            if name == "rank_query":
                a = model.encode(q, model.query).numpy()
                b = online.infer(name, q=q.numpy())
            else:
                a = model(q, d).numpy()
                b = online.infer(name, q=q.numpy(), d=d.numpy()).ravel()
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)
        print(name, abs(a - b).max())


def main():
    user = "sim-" + uuid4().hex

    def rec(port):
        return (
            send(port, user, "recommendations", params={"user_id": "ignored", "top_k": 3})
            .raise_for_status()
            .json()
        )

    first = rec(8011)
    item = first["items"][0]["product_id"]
    assert rec(8012)["items"][0]["product_id"] == item
    event = dict(
        event_id=uuid4().hex,
        request_id=first["request_id"],
        user_id="ignored",
        kind="impression",
        position=1,
        product_id=item,
    )

    def post(**updates):
        return send(8011, user, "events", json={**event, **updates})

    assert send(8012, user + "x", "events", json=event).status_code == 409
    assert post(kind="purchase").status_code == 403
    assert post(position=2).status_code == 409
    assert post().raise_for_status().json()["recorded"]
    assert not post().raise_for_status().json()["recorded"]
    assert post(kind="click", event_id=uuid4().hex).raise_for_status().json()["recorded"]
    for port in [8011, 8012]:
        assert item not in [x["product_id"] for x in rec(port)["items"]]
    print("replicas, duplicate, forged attribution, purchase passed", flush=True)
    deadline = time.monotonic() + 65
    store = Online("http://127.0.0.1:6566", 1)
    while store.activity(user) != 1:
        if time.monotonic() > deadline:
            raise TimeoutError("Feast features")
        time.sleep(0.5)
    second = rec(8012)
    assert (
        post(
            event_id=uuid4().hex,
            request_id=second["request_id"],
            product_id=second["items"][0]["product_id"],
        )
        .raise_for_status()
        .json()["recorded"]
    )
    deadline = time.monotonic() + 15
    while store.activity(user) != 0.5:
        if time.monotonic() > deadline:
            raise TimeoutError("Feast second update")
        time.sleep(0.5)
    print("Feast click/impression=1 then 0.5")
    candidate = (
        send(8013, user, "products/search", params={"q": "蓝牙耳机"}).raise_for_status().json()
    )
    print(candidate["strategy"])
    assert candidate["items"] and not candidate["strategy"].endswith(".fallback")
    assert client.get("http://127.0.0.1:8012/v1/products/search?q=test").status_code == 401
    gw = "http://127.0.0.1:8095/api/rank/v1/"
    result = client.get(gw + "recommendations?user_id=spoof").raise_for_status().json()
    assert result["user_id"] != "spoof"
    assert client.get(gw + "recommendations?user_id=other").json()["user_id"] == result["user_id"]
    assert client.post(gw + "events", json=event).status_code == 409
    print("gateway passed")
    parity()


if __name__ == "__main__":
    main()
