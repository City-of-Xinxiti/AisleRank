"""Check outage behavior with an isolated Rank process and live dependencies."""

from pathlib import Path

from fastapi.testclient import TestClient

from aislerank.config import Settings
from aislerank.main import create_app

ROOT = Path(__file__).resolve().parents[3]
TRITON = "http://127.0.0.1:8100"
ELASTIC = "http://127.0.0.1:19200"


def main():
    app = create_app(
        Settings(
            _env_file=None,
            engine="indexed",
            index_path=ROOT / "data/processed/v4/catalog-v2.db",
            vector_root=ROOT / "data/processed/vectors",
            encoder_root=ROOT / "data/raw",
            tower_path=ROOT / "data/processed/esci/towers.pt",
            triton_url=TRITON,
            elastic_url=ELASTIC,
            elastic_candidates=True,
            semantic_timeout_ms=2000,
        )
    )
    with TestClient(app) as api:

        def search(q, **kwargs):
            return api.get("/v1/products/search", params=dict(q=q, **kwargs))

        vectors = app.state.service._retriever.vectors
        pinned = search("guitar").raise_for_status().json()["page_strategy"]
        assert not pinned.endswith(".fallback")
        for service, q in [
            (vectors.remote, "acoustic guitar"),
            (vectors.elastic, "wireless microphone"),
        ]:
            url = service.url
            service.url = url + "/unavailable"
            try:
                page = search(q).raise_for_status().json()
                assert page["items"] and page["strategy"].endswith(".fallback")
                assert search(q, page=2, page_strategy=pinned).status_code == 503
            finally:
                service.url = url
            assert (
                search(q, page=2, page_strategy=page["page_strategy"]).json()["strategy"]
                == page["strategy"]
            )
            assert search(q).raise_for_status().json()["page_strategy"] == pinned
            print(url, "fallback, pinned pagination, recovery passed")


if __name__ == "__main__":
    main()
