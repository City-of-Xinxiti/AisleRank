"""Compose retrieval, hard filters, ordering and grouped presentation."""

import hashlib
from collections import Counter
from threading import Lock

from fastapi import HTTPException

from aislerank.config import Settings
from aislerank.data.catalog import load_catalog
from aislerank.retrieval.query import normalize_keyword_query
from aislerank.retrieval.tfidf import TfidfRetriever
from aislerank.schemas.catalog import (
    Product,
    ProductResponse,
    RecommendationRequest,
    RecommendationResponse,
    SearchGroup,
    SearchRequest,
    SearchResponse,
)


class ProductService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = Lock()
        self._products: tuple[Product, ...] = ()
        self._retriever: TfidfRetriever | None = None
        self._catalog_id = settings.catalog_id
        self._by_id: dict[str, list[int]] = {}

    @property
    def ready(self) -> bool:
        return self._retriever is not None

    @property
    def record_count(self) -> int:
        return len(self._products)

    def _ensure_loaded(self) -> None:
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            paths = list(self.settings.catalog_paths)
            if self.settings.catalog_path is not None:
                paths.append(self.settings.catalog_path)
            if not paths:
                raise HTTPException(
                    503, "尚未配置商品目录，请设置 RANK_CATALOG_PATH 或 RANK_CATALOG_PATHS。"
                )
            if len({path.name for path in paths}) != len(paths):
                raise HTTPException(503, "多个目录文件名重复，无法区分来源记录，请使用不同文件名。")
            products = []
            try:
                for path in paths:
                    products.extend(load_catalog(path))
            except (OSError, ValueError) as exc:
                raise HTTPException(503, "商品目录加载失败，请检查文件和元数据格式。") from exc
            if not products:
                raise HTTPException(503, "商品目录没有有效商品记录。")
            retriever = TfidfRetriever()
            retriever.fit(products)
            by_id: dict[str, list[int]] = {}
            digest = hashlib.sha256()
            for index, product in enumerate(products):
                by_id.setdefault(product.product_id, []).append(index)
                digest.update(product.model_dump_json().encode("utf-8"))
                digest.update(b"\n")
            self._products = tuple(products)
            self._by_id = by_id
            self._catalog_id = (
                self.settings.catalog_id
                if self.settings.catalog_id != "unconfigured"
                else f"tfidf-{digest.hexdigest()[:16]}"
            )
            # Publish the complete index last; other requests never see a partial build.
            self._retriever = retriever

    def search_products(self, request: SearchRequest) -> SearchResponse:
        try:
            query = normalize_keyword_query(request.query)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        self._ensure_loaded()
        assert self._retriever is not None
        # Score all positive matches before truncating so budget/grouping cannot hide
        # eligible records below the initial Top-K.
        ranked = []
        for candidate in self._retriever.search(query, top_k=None):
            product = self._products[candidate.row_index]
            if request.group_id is not None and product.product_id != request.group_id:
                continue
            if request.currency is not None and product.currency != request.currency:
                continue
            if request.max_price is not None and (
                product.price is None or product.price > request.max_price
            ):
                continue
            if request.min_rating is not None and (
                product.average_rating is None or product.average_rating < request.min_rating
            ):
                continue
            if request.sort == "price_asc" and product.price is None:
                continue
            ranked.append(candidate)

        if request.sort == "price_asc":
            ranked.sort(
                key=lambda candidate: (
                    self._products[candidate.row_index].price,
                    -candidate.score,
                    candidate.row_index,
                )
            )
        elif request.sort == "rating_desc":
            ranked.sort(
                key=lambda candidate: (
                    -(self._products[candidate.row_index].average_rating or 0),
                    -candidate.score,
                    candidate.row_index,
                )
            )
        totals = Counter(candidate.product_id for candidate in ranked)
        visible = []
        counts: Counter[str] = Counter()
        for candidate in ranked:
            if request.group_id is None and counts[candidate.product_id] >= request.per_group_limit:
                continue
            visible.append(candidate)
            counts[candidate.product_id] += 1
        offset = (request.page - 1) * request.top_k
        selected = visible[offset : offset + request.top_k]
        items = [
            self._products[candidate.row_index].model_copy(update={"score": candidate.score})
            for candidate in selected
        ]
        return SearchResponse(
            catalog_id=self._catalog_id,
            query=request.query,
            items=items,
            groups=[
                SearchGroup(product_id=product_id, total_matches=totals[product_id])
                for product_id in dict.fromkeys(item.product_id for item in items)
            ],
            total_matches=len(ranked),
            total_groups=len(totals),
            visible_total=len(visible),
            page=request.page,
            has_more=offset + len(selected) < len(visible),
        )

    def get_product(
        self,
        product_id: str,
        source_dataset: str | None = None,
        source_record_id: str | None = None,
    ) -> ProductResponse:
        if (source_dataset is None) != (source_record_id is None):
            raise HTTPException(422, "source_dataset 和 source_record_id 必须一起传递。")
        self._ensure_loaded()
        indices = self._by_id.get(product_id, [])
        if source_dataset is not None:
            indices = [
                index
                for index in indices
                if (
                    self._products[index].source.dataset == source_dataset
                    and self._products[index].source.record_id == source_record_id
                )
            ]
        if not indices:
            raise HTTPException(404, "未找到该商品或指定来源记录。")
        return ProductResponse(catalog_id=self._catalog_id, item=self._products[indices[0]])

    def recommend_products(self, request: RecommendationRequest) -> RecommendationResponse:
        """TODO A-05: implement recommendations and an explicit cold-start strategy."""
        raise NotImplementedError("A-05: implement recommendations and cold start")
