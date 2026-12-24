"""Compose retrieval, hard filters, ordering and grouped presentation."""

import hashlib
import sqlite3
from collections import Counter
from threading import Lock

from fastapi import HTTPException

from aislerank.config import Settings
from aislerank.data.catalog import load_catalog
from aislerank.evaluation.funnel import exclude, stage
from aislerank.recommendation.diverse import diversify
from aislerank.recommendation.recommender import Feedback, Recommender, interactions
from aislerank.retrieval.elastic import Elastic
from aislerank.retrieval.hybrid import BM25, Hybrid
from aislerank.retrieval.indexed import Indexed
from aislerank.retrieval.query import accepts, parse
from aislerank.retrieval.relations import OPTIONS, classify, complete, relation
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
    def __init__(self, settings: Settings, *, feedback=None) -> None:
        if settings.feedback_model and settings.feedback_model.is_dir():
            import json
            from pathlib import Path

            manifest = json.loads((settings.feedback_model / "active.json").read_text())
            model = Path(manifest["model"])
            if hashlib.sha256(model.read_bytes()).hexdigest() != manifest["digest"]:
                raise ValueError("Ranker digest mismatch")
            settings = settings.model_copy(update={"feedback_model": model})
        self.settings = settings
        self._lock = Lock()
        self.cache = None
        artifacts = [
            p
            for p in (
                settings.query_rules,
                settings.ranker_path,
                settings.feedback_model,
                settings.tower_path,
                settings.neural_dir / "cross.pt" if settings.neural_dir else None,
            )
            if p and p.is_file()
        ]
        version = hashlib.sha256()
        for path in artifacts:
            with path.open("rb") as f:
                version.update(hashlib.file_digest(f, "sha256").digest())
        self.strategy = "-".join(
            [
                settings.release,
                settings.engine,
                "vectors" if settings.vector_root else "lexical",
                version.hexdigest()[:12],
            ]
        )
        if settings.candidate_policy != "legacy" or settings.graph_enabled:
            self.strategy += (
                "-"
                + hashlib.sha256(
                    repr(
                        (
                            settings.candidate_policy,
                            settings.candidate_budget,
                            sorted(settings.channel_weights.items()),
                            settings.graph_enabled,
                        )
                    ).encode()
                ).hexdigest()[:12]
            )
        if settings.redis_url:
            from aislerank.services.cache import SearchCache

            self.cache = SearchCache(settings.redis_url, self.strategy)
        self.features = None
        if settings.feast_url:
            from aislerank.services.online import Online

            self.features = Online(settings.feast_url, 0.08)
            self.strategy += "-hourly"
        self.rewrites = {}
        if settings.query_rules:
            import json

            self.rewrites = json.loads(settings.query_rules.read_text())
        self._queries = Counter()
        self._products: tuple[Product, ...] | Indexed = ()
        self._retriever: TfidfRetriever | BM25 | Hybrid | Elastic | Indexed | None = None
        if feedback is not None:
            self.feedback = feedback
        elif settings.postgres_dsn:
            from aislerank.data.shared import SharedFeedback

            self.feedback = SharedFeedback(settings)
        else:
            self.feedback = Feedback(settings.feedback_db)
        from aislerank.recommendation.policy import Policy

        self.policy = Policy(settings)
        self._recommender = None
        self._catalog_id = settings.catalog_id
        self._price_currencies: list[str] = []
        self._by_id: dict[str, list[int]] = {}

    @property
    def ready(self) -> bool:
        return self._retriever is not None

    @property
    def record_count(self) -> int:
        if isinstance(self._products, Indexed):
            return self._products.count
        return len(self._products)

    def _ensure_loaded(self) -> None:
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            if self.settings.engine == "indexed":
                if not self.settings.index_path:
                    raise HTTPException(503, "请配置商品索引路径。")
                try:
                    from aislerank.ranking.feedback import load_weights

                    index = Indexed(self.settings.index_path)
                    if self.settings.preload_index or self.settings.vector_root:
                        index.prepare()
                    if self.settings.vector_root:
                        from aislerank.retrieval.catalog_vectors import CatalogVectors

                        index.vectors = CatalogVectors(index, self.settings)
                        index.vector_recommendations = self.settings.vector_recommendations
                        self.strategy += (
                            "-"
                            + index.vectors.version
                            + ("-adaptive" if self.settings.adaptive_fusion else "")
                        )
                        index.vectors.timer = getattr(self, "stage_timer", None)
                        if self.cache:
                            self.cache.release = self.strategy
                    if self.settings.matching_root:
                        from aislerank.retrieval.matching import Matching

                        index.matching = Matching(
                            self.settings.matching_root, index, self.settings.matching_modes
                        )
                        self.strategy = self.strategy.replace(
                            "-indexed-lexical-", "-indexed-matching-"
                        )
                        self.strategy += (
                            "-" + index.matching.version + "-" + "-".join(index.matching.modes)
                        )
                        if self.cache:
                            self.cache.release = self.strategy
                    index.channel_counts = getattr(self, "channel_counts", None)
                    index.stage_timer = getattr(self, "stage_timer", None)
                    if self.settings.segment_root:
                        import json

                        import lightgbm as lgb

                        root = self.settings.segment_root
                        data = json.loads((root / "segment-popular.json").read_text())
                        model = lgb.Booster(model_file=str(root / "segment-model.txt"))
                        if (
                            data["catalog"] != index.catalog_id
                            or model.num_feature() != 8
                            or not index.vectors
                        ):
                            raise ValueError("Invalid segment model snapshot")
                        index.segment = model, data["counts"]
                    index.weights = load_weights(self.settings.feedback_model, index.catalog_id)
                except (
                    ValueError,
                    TypeError,
                    OSError,
                    sqlite3.Error,
                    ImportError,
                    RuntimeError,
                ) as exc:
                    raise HTTPException(503, "请检查商品索引和排序模型。") from exc
                self._products = index
                self._catalog_id = index.catalog_id
                self._price_currencies = index.price_currencies
                self._retriever = index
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
            match self.settings.engine:
                case "hybrid":
                    retriever = Hybrid(
                        self.settings.neural_dir,
                        self.settings.ranker_path,
                        self.settings.multilingual_dir,
                        settings=self.settings,
                        adaptive=self.settings.adaptive_fusion,
                    )
                case "bm25":
                    retriever = BM25()
                case "elastic":
                    retriever = Elastic(self.settings.elastic_url)
                case _:
                    retriever = TfidfRetriever()
            try:
                retriever.fit(products)
            except (OSError, RuntimeError, ImportError) as exc:
                raise HTTPException(503, "搜索索引加载失败。") from exc
            by_id: dict[str, list[int]] = {}
            digest = hashlib.sha256()
            for index, product in enumerate(products):
                by_id.setdefault(product.product_id, []).append(index)
                digest.update(product.model_dump_json().encode("utf-8"))
                digest.update(b"\n")
            self._products = tuple(products)
            self._price_currencies = sorted(
                {p.currency for p in products if p.currency and p.price is not None}
            )
            self._by_id = by_id
            self._catalog_id = (
                self.settings.catalog_id
                if self.settings.catalog_id != "unconfigured"
                else f"catalog-{digest.hexdigest()[:16]}"
            )
            if (
                self.policy.generated or self.policy.graph or self.policy.model
            ) and self.settings.catalog_id == "unconfigured":
                from aislerank.recommendation.policy import identity

                self.policy.catalog_alias = identity(
                    sorted(products, key=lambda p: p.source.dataset)
                )
            # Publish the complete index last; other requests never see a partial build.
            self._retriever = retriever

    def search_products(self, request: SearchRequest, *, shadow=False) -> SearchResponse:
        if not shadow and request.page == 1 and not request.group_id and request.query in OPTIONS:
            with self._lock:
                self._queries[request.query] += 1
        if self.cache and not request.user_id:
            self._ensure_loaded()
            return self.cache.read_through(self._catalog_id, request, self._search)
        return self._search(request)

    def suggest(self, prefix, limit):
        base = complete(prefix, self._queries, limit)
        if not self.rewrites:
            return base
        self._ensure_loaded()
        if self.rewrites["catalog"] != self._catalog_id:
            return base
        hot = [q for q in self.rewrites["hot"] if q.startswith(prefix.strip().casefold())]
        return list(dict.fromkeys(hot + base))[:limit]

    def _search(self, request: SearchRequest) -> SearchResponse:
        if self.rewrites and request.sort == "relevance":
            from aislerank.retrieval.rewrite import normalize

            self._ensure_loaded()
            target = self.rewrites["rules"].get(normalize(request.query))
            if target and self.rewrites["catalog"] == self._catalog_id:
                original = request.query
                baseline = self._retrieve_page(request)
                if baseline.total_matches == 0:
                    result = self._retrieve_page(request.model_copy(update={"query": target}))
                    return result.model_copy(update={"query": original})
                return baseline
        return self._retrieve_page(request)

    def _retrieve_page(self, request):
        try:
            intent = parse(
                request.query,
                self.settings.multilingual_dir is not None and self.settings.engine == "hybrid",
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        stage("parse", query=intent.query)
        self._ensure_loaded()
        assert self._retriever is not None
        if isinstance(self._retriever, Indexed):
            token = self._catalog_id + "." + self.strategy
            lexical = request.page_strategy == token + ".fallback"
            if request.page_strategy and request.page_strategy not in {token, token + ".fallback"}:
                raise HTTPException(409, "商品列表已更新，请重新搜索。")
            if self._retriever.vectors:
                from aislerank.retrieval.catalog_vectors import SemanticUnavailable

                try:
                    page = self._retriever.page_candidates(intent, request, lexical)
                except SemanticUnavailable as exc:
                    if request.page_strategy:
                        raise HTTPException(503, "请稍后重试加载此页。") from exc
                    lexical = True
                    page = self._retriever.page_candidates(intent, request, True)
            else:
                page = self._retriever.page_candidates(intent, request)
            ranked, labels, totals, visible = page
            alternatives = Counter(labels)
        else:
            ranked, alternatives = self._memory_candidates(request, intent)
            totals = Counter(candidate.product_id for candidate in ranked)
            visible = []
            counts: Counter[str] = Counter()
            for candidate in ranked:
                if (
                    request.group_id is None
                    and counts[candidate.product_id] >= request.per_group_limit
                ):
                    continue
                visible.append(candidate)
                counts[candidate.product_id] += 1
        stage("group", visible)
        offset = (request.page - 1) * request.top_k
        selected = visible[offset : offset + request.top_k]
        if request.user_id and request.sort == "relevance":
            recent = self.feedback.recent(request.user_id)
            if recent:
                from aislerank.recommendation.profile import personalize

                if isinstance(self._retriever, Indexed):
                    activity = self.features.activity(request.user_id) if self.features else None
                    strength = 4 if activity is None else 3 + activity
                    history = {p: self._retriever.indices(p) for p in recent}
                    selected = personalize(
                        selected,
                        self._products,
                        recent,
                        {p: v for p, v in history.items() if v},
                        strength,
                    )
                else:
                    selected = personalize(selected, self._products, recent, self._by_id)
        cards = (
            self._products.cards(tuple(c.row_index for c in selected))
            if isinstance(self._products, Indexed)
            else [self._products[c.row_index] for c in selected]
        )
        items = [
            card.model_copy(update={"score": c.score})
            for card, c in zip(cards, selected, strict=True)
        ]
        stage("page", selected)
        strategy = self.strategy
        page_strategy = None
        if isinstance(self._retriever, Indexed):
            if lexical:
                strategy += ".fallback"
            page_strategy = self._catalog_id + "." + strategy
        return SearchResponse(
            price_currencies=self._price_currencies,
            page_strategy=page_strategy,
            strategy=strategy,
            catalog_id=self._catalog_id,
            query=request.query,
            items=items,
            suggestions=[name for name, _ in alternatives.most_common(4)]
            if not ranked and not request.group_id
            else [],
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

    def _memory_candidates(self, request, intent):
        query = intent.query
        assert self._retriever is not None
        # Score all positive matches before truncating so budget/grouping cannot hide
        # eligible records below the initial Top-K.
        target = classify(query)
        alternatives = Counter()
        ranked = []
        for candidate in self._retriever.search(query, top_k=None):
            product = self._products[candidate.row_index]
            eligible, label = relation(target, product.title)
            if not eligible:
                if label and not target.accessory:
                    alternatives[label] += 1
                exclude(candidate, "relation")
                continue
            if not accepts(product, intent):
                exclude(candidate, "attribute")
                continue
            if request.group_id is not None and product.product_id != request.group_id:
                exclude(candidate, "group")
                continue
            if request.currency is not None and product.currency != request.currency:
                exclude(candidate, "currency")
                continue
            if request.max_price is not None and (
                product.price is None or product.price > request.max_price
            ):
                exclude(candidate, "price")
                continue
            if request.min_rating is not None and (
                product.average_rating is None or product.average_rating < request.min_rating
            ):
                exclude(candidate, "rating")
                continue
            if request.sort == "price_asc" and product.price is None:
                exclude(candidate, "missing_price")
                continue
            ranked.append(candidate)

        stage("filters", ranked)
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
        elif isinstance(self._retriever, Hybrid):
            ranked = self._retriever.rank(query, ranked)
        stage("rank", ranked)
        return ranked, alternatives

    def get_product(
        self,
        product_id: str,
        source_dataset: str | None = None,
        source_record_id: str | None = None,
    ) -> ProductResponse:
        if (source_dataset is None) != (source_record_id is None):
            raise HTTPException(422, "source_dataset 和 source_record_id 必须一起传递。")
        self._ensure_loaded()
        indices = (
            self._retriever.indices(product_id)
            if isinstance(self._retriever, Indexed)
            else self._by_id.get(product_id, [])
        )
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

    def recommendation_mode(self, user_id, allocated=None):
        from aislerank.services.releases import assignment

        if allocated is not None:
            for exp in self.settings.experiments:
                if exp.layer == "recommendation" and exp.id in allocated:
                    return allocated[exp.id]
        if self.settings.segment_root and self.settings.engine == "indexed":
            return "segment"
        return assignment(
            user_id,
            "itemcf-v1",
            {
                "itemcf": self.settings.itemcf_percent,
                "multi_interest": self.settings.multi_interest_percent,
            },
        )

    def recommend_products(
        self, request: RecommendationRequest, *, mode=None, candidate=False
    ) -> RecommendationResponse:
        self._ensure_loaded()
        strength = self.settings.mmr_strength
        mode = mode or self.recommendation_mode(request.user_id)
        enabled = self.policy.enabled and (candidate or not self.settings.recommendation_shadow)
        limit = request.top_k * (4 if strength or enabled else 1)
        recent = self.feedback.recent(request.user_id)

        def response(items):
            if enabled:
                items = self.policy.rank(self, request.user_id, recent, items, request.top_k)
            return RecommendationResponse(
                price_currencies=self._price_currencies,
                user_id=request.user_id,
                catalog_id=self._catalog_id,
                items=diversify(items, request.top_k, strength, mode)
                if strength
                else items[: request.top_k],
            )

        if isinstance(self._retriever, Indexed):
            items = self._retriever.recommend(
                recent,
                limit,
                mode,
            )
            return response(items)
        with self._lock:
            if self._recommender is None:
                path = self.settings.review_events
                try:
                    self._recommender = Recommender(
                        self._products, interactions(path) if path else ()
                    )
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise HTTPException(503, "推荐数据加载失败。") from exc
        ids = self._recommender.recommend(
            request.user_id,
            limit,
            recent,
            mode,
        )
        return response([self._recommender.catalog[p] for p in ids])
