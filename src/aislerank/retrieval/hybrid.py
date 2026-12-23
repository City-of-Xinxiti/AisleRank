"""Sparse postings and reciprocal rank fusion with record-level identity."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from aislerank.evaluation.funnel import stage
from aislerank.retrieval.budget import Graph, allocate
from aislerank.retrieval.tfidf import TfidfRetriever
from aislerank.schemas.retrieval import Candidate


class BM25:
    def fit(self, products):
        self.products = tuple(products)
        self.vectorizer = CountVectorizer(
            strip_accents="unicode", stop_words="english", token_pattern=r"(?u)\b\w[\w-]*\b"
        )
        docs = [
            " ".join(
                [
                    p.title if not p.title.startswith("商品名称缺失") else "",
                    *p.features,
                    *p.description,
                ]
            )
            for p in self.products
        ]
        self.matrix = None
        if not any(self.vectorizer.build_analyzer()(doc) for doc in docs):
            return
        counts = self.vectorizer.fit_transform(docs).astype(float)
        lengths = counts.sum(axis=1).A1
        df = counts.getnnz(axis=0)
        idf = np.log1p((len(docs) - df + 0.5) / (df + 0.5))
        norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
        counts.data = (
            counts.data
            * 2.2
            / (counts.data + np.repeat(norm, np.diff(counts.indptr)))
            * idf[counts.indices]
        )
        self.matrix = counts.tocsc()

    def search(self, query, top_k=10):
        if self.matrix is None:
            return []
        scores = (self.matrix @ self.vectorizer.transform([query]).T).tocoo()
        rows = sorted(zip(scores.row, scores.data, strict=True), key=lambda x: (-x[1], x[0]))
        return [
            Candidate(row_index=int(i), product_id=self.products[i].product_id, score=float(s))
            for i, s in rows[:top_k]
        ]


def fuse(channels, offset=60):
    rows = {}
    scores = {}
    for results in channels:
        for rank, c in enumerate(results, 1):
            rows[c.row_index] = c
            scores[c.row_index] = scores.get(c.row_index, 0) + 1 / (offset + rank)
    return [
        rows[i].model_copy(update={"score": scores[i]})
        for i in sorted(rows, key=lambda i: (-scores[i], i))
    ]


class Hybrid:
    def __init__(
        self,
        neural_dir=None,
        ranker_path=None,
        multilingual_dir=None,
        adaptive=False,
        settings=None,
    ):
        self.settings = settings
        self.adaptive = adaptive
        self.multilingual_dir = multilingual_dir
        self.neural_dir = neural_dir
        self.ranker_path = ranker_path
        self.channels = [TfidfRetriever(), BM25()]

    def fit(self, products):
        self.products = products
        self.graph = Graph(products) if self.settings and self.settings.graph_enabled else None
        self.model = None
        self.multilingual = None
        if self.multilingual_dir:
            from aislerank.retrieval.multilingual import Multilingual

            self.multilingual = Multilingual(self.multilingual_dir)
            self.multilingual.fit(products)
        self.neural = None
        if self.neural_dir:
            from aislerank.ranking.inference import Neural

            self.neural = Neural(self.neural_dir, products)
        if self.ranker_path:
            from lightgbm import Booster

            self.model = Booster(model_file=str(self.ranker_path))
            self.feature_channels = [TfidfRetriever(), BM25()]
            titles = [p.model_copy(update={"description": [], "features": []}) for p in products]
            for engine in self.feature_channels:
                engine.fit(titles)
        for engine in self.channels:
            engine.fit(products)

    def search(self, query, top_k=10):
        channels = []
        names = ["tfidf", "bm25"]
        for name, engine in zip(names, self.channels, strict=True):
            channels.append(engine.search(query, None))
            stage(name, channels[-1])
        if self.neural:
            channels.append(self.neural.search(query))
            names.append("tower")
            stage("tower", channels[-1])
        if self.multilingual:
            try:
                channels.append(self.multilingual.search(query))
                names.append("vector")
                stage("vector", channels[-1])
            except TimeoutError:
                import logging

                logging.getLogger(__name__).warning("Vector retrieval timed out")
        if self.adaptive and len(channels) > 2:
            # Reserve more semantic slots for queries with sparse lexical evidence.
            cap = 20 if min(map(len, channels[:2])) >= 100 else 100
            channels = channels[:2] + [hits[:cap] for hits in channels[2:]]
        if self.graph:
            names.append("graph")
            channels.append(self.graph.search(query))
            stage("graph", channels[-1])
        ranked = fuse(channels)
        stage("fusion", ranked)
        if self.settings and self.settings.candidate_policy != "legacy":
            cfg = self.settings
            if cfg.candidate_policy == "rrf":
                ranked = ranked[: cfg.candidate_budget]
            else:
                keep = allocate(
                    dict(zip(names, channels, strict=True)),
                    cfg.candidate_budget,
                    cfg.candidate_policy,
                    cfg.channel_weights,
                )
                ranked = [c for c in ranked if c.row_index in keep]
            stage("budget", ranked)
        return ranked[:top_k]

    def rank(self, query, ranked):
        from aislerank.ranking.reranker import features, rerank

        if not ranked:
            return ranked
        if self.model:
            tf, bm = [
                {c.row_index: c.score for c in e.search(query, None)} for e in self.feature_channels
            ]
            x = [
                features(
                    query,
                    self.products[c.row_index].title,
                    tf.get(c.row_index, 0),
                    bm.get(c.row_index, 0),
                )
                for c in ranked
            ]
            scores = self.model.predict(np.asarray(x), num_threads=1)
            ranked = [ranked[i] for i in np.argsort(-scores, kind="stable")]
        else:
            ranked = rerank(query, ranked, self.products)
        if self.neural:
            ranked = self.neural.rerank(query, ranked[:50]) + ranked[50:]
        return ranked
