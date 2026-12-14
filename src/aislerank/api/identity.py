import hashlib
import hmac
import time

from fastapi import HTTPException, Request


async def authenticate(request: Request):
    secret = request.app.state.settings.gateway_secret
    if not secret:
        return
    headers = request.headers
    ts = headers.get("x-aisle-time", "")
    visitor = headers.get("x-aisle-user", "")
    if (
        not ts.isascii()
        or not ts.isdigit()
        or len(ts) > 12
        or abs(int(ts) - time.time()) > 30
        or not visitor
    ):
        raise HTTPException(401, "请重新访问。")
    body = await request.body()
    path = request.scope["raw_path"].decode("ascii")
    query = request.scope["query_string"].decode("ascii")
    data = "\n".join(
        [
            request.method,
            path,
            query,
            visitor,
            ts,
            headers.get("x-gateway-request-id", ""),
            headers.get("x-rank-shadow", ""),
            hashlib.sha256(body).hexdigest(),
        ]
    )
    expected = hmac.digest(secret.encode(), data.encode(), "sha256").hex()
    if not hmac.compare_digest(expected.encode(), headers.get("x-aisle-signature", "").encode()):
        raise HTTPException(401, "请重新访问。")
    request.state.visitor = visitor
