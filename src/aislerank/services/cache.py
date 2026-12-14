"""Cache catalog-scoped public result pages by query and release."""

from hashlib import sha256

from aislerank.schemas.catalog import SearchResponse


class SearchCache:
    def __init__(self, url, release):
        from redis import Redis

        self.client = Redis.from_url(url, socket_timeout=0.2, socket_connect_timeout=0.2)
        self.release = release

    def read_through(self, catalog_id, request, load):
        from redis.exceptions import RedisError

        key = (
            "rank:"
            + sha256(
                (self.release + "|" + catalog_id + "|" + request.model_dump_json()).encode()
            ).hexdigest()
        )
        try:
            data = self.client.get(key)
            if data:
                page = SearchResponse.model_validate_json(data)
                if page.catalog_id == catalog_id and page.query == request.query:
                    return page
        except (RedisError, ValueError):
            return load(request)
        result = load(request)
        if (result.page_strategy or "").endswith(".fallback"):
            return result
        try:
            self.client.setex(key, 60, result.model_dump_json())
        except RedisError:
            pass
        return result
