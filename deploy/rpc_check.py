"""Compare loopback gRPC product IDs to the HTTP contract."""

import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
from fastapi.testclient import TestClient
from grpc_tools import protoc

from aislerank.config import Settings
from aislerank.main import create_app
from aislerank.schemas.catalog import SearchRequest


def run():
    root = Path(__file__).parent.resolve()
    with tempfile.TemporaryDirectory() as folder:
        if protoc.main(
            [
                "grpc_tools.protoc",
                f"-I{root}",
                f"--python_out={folder}",
                f"--grpc_python_out={folder}",
                str(root / "search.proto"),
            ]
        ):
            raise RuntimeError("Protobuf compilation failed")
        sys.path.insert(0, folder)
        import search_pb2 as pb
        import search_pb2_grpc as rpc

        sys.path.pop(0)
        app = create_app(
            Settings(
                _env_file=None,
                catalog_paths=sorted(Path("data/processed/search_sample").glob("meta_*.jsonl")),
                log_level="ERROR",
            )
        )

        class Search(rpc.RetrievalServicer):
            def Search(self, request, context):
                response = app.state.service.search_products(
                    SearchRequest(query=request.q, top_k=request.top_k)
                )
                return pb.Results(
                    product_ids=[p.product_id for p in response.items],
                    catalog_id=response.catalog_id,
                )

        with ThreadPoolExecutor(2) as pool, TestClient(app) as client:
            server = grpc.server(pool)
            rpc.add_RetrievalServicer_to_server(Search(), server)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            try:
                with grpc.insecure_channel(
                    f"127.0.0.1:{port}", options=[("grpc.enable_http_proxy", 0)]
                ) as channel:
                    stub = rpc.RetrievalStub(channel)
                    for q in ("吉他", "咖啡机", "无线麦克风", "洗面奶"):
                        body = client.get("/v1/products/search", params={"q": q}).json()
                        result = stub.Search(pb.Query(q=q, top_k=10), timeout=3)
                        assert result.catalog_id == body["catalog_id"]
                        assert list(result.product_ids) == [p["product_id"] for p in body["items"]]
                    print("HTTP/gRPC parity: 4 queries")
            finally:
                server.stop(0).wait()


if __name__ == "__main__":
    run()
