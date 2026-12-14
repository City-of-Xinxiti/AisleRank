"""Read validated catalog IVF indexes and score candidates by document ID."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
from time import monotonic

import faiss
import numpy as np

from aislerank.data.vector_build import checksum, fingerprint
from aislerank.ranking.catalog_rank import features
from aislerank.retrieval.multilingual import Multilingual

PREFIX = "Represent this sentence for searching relevant passages: "


class SemanticUnavailable(RuntimeError):
    pass


def probe_count(q, default):
    from aislerank.retrieval.query import TERMS
    from aislerank.retrieval.relations import classify

    if classify(q).family or any(k in q for k in TERMS) or q in TERMS.values():
        return default
    return max(default, 256)


class Channel:
    def __init__(self, root, folder, catalog, count):
        path = root / catalog / folder.name
        meta = json.loads((path / "validation.json").read_text())
        if (meta["catalog"], meta["count"], meta["encoder"]) != (
            catalog,
            count,
            fingerprint(folder),
        ):
            raise ValueError("Vector snapshot mismatch")
        if checksum(path / "ivf.faiss") != meta["sha256"]:
            raise ValueError("FAISS file checksum mismatch")
        self.version = meta["encoder"] + meta["sha256"]
        self.model = Multilingual(folder)
        self.index = faiss.read_index(str(path / "ivf.faiss"))
        if self.index.ntotal != count or self.index.d != 384 or self.index.nprobe != meta["nprobe"]:
            raise ValueError("Vector index mismatch")
        self.index.make_direct_map()

    def search(self, q, adaptive=False):
        faiss.omp_set_num_threads(1)
        vec = self.model.encode([(PREFIX if self.model.cls else "") + q])
        params = (
            faiss.SearchParametersIVF(nprobe=probe_count(q, self.index.nprobe))
            if adaptive
            else None
        )
        scores, ids = self.index.search(vec, 300, params=params)
        return vec[0], {
            int(i) + 1: float(s) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0
        }

    def neighbors(self, key, k):
        faiss.omp_set_num_threads(1)
        scores, ids = self.index.search(self.index.reconstruct(key - 1)[None, :], k + 1)
        return [
            (int(i) + 1, float(s))
            for i, s in zip(ids[0], scores[0], strict=True)
            if i >= 0 and i != key
        ][:k]


class CatalogVectors:
    def __init__(self, index, settings):
        self.channels = [
            Channel(
                settings.vector_root, settings.encoder_root / name, index.catalog_id, index.count
            )
            for name in ("bge-small-en-v1.5", "multilingual")
        ]
        self.version = hashlib.sha256(
            "".join(c.version for c in self.channels).encode()
        ).hexdigest()[:12]
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="catalog")
        self.budget = settings.semantic_timeout_ms / 1000
        self.adaptive = settings.adaptive_fusion
        self.deep_probes = settings.deep_probes
        if self.deep_probes:
            self.version += "-deep"
        self.breaker = Lock()
        self.failures = 0
        self.retry_at = 0
        self.timer = None
        self.lookup = lru_cache(256)(self._lookup)
        for channel in self.channels:
            channel.search = lru_cache(256)(channel.search)
        self.titles = None
        if settings.tower_path:
            from aislerank.data.title_channels import Titles

            self.titles = Titles(index, settings.vector_root, settings.tower_path)
            self.titles.lookup = lru_cache(256)(self.titles.lookup)
        from aislerank.services.online import Online

        self.remote = Online(settings.triton_url) if settings.triton_url else None
        self.elastic = Online(settings.elastic_url) if settings.elastic_candidates else None
        if self.remote:
            self.version += "-triton1"
            if settings.triton_digest:
                self.version += "-" + settings.triton_digest
            if self.titles:
                self.titles.remote = self.remote
        if self.elastic:
            self.version += "-es"
        self.catalog = index.catalog_id
        self.ranker = None
        self.cross = None
        if settings.ranker_path:
            import lightgbm as lgb

            self.ranker = lgb.Booster(model_file=str(settings.ranker_path))
            if self.ranker.num_feature() not in (9, 15):
                raise ValueError("Expected catalog ranker")
        if settings.neural_dir and not self.remote:
            import torch

            from aislerank.ranking.encoders import CrossEncoder

            self.cross = CrossEncoder()
            self.cross.load_state_dict(
                torch.load(settings.neural_dir / "cross.pt", map_location="cpu", weights_only=True)
            )
            self.cross.eval()

    def timed(self, name, fn, text):
        start = monotonic()
        try:
            return fn(text, self.deep_probes) if name != "titles" else fn(text)
        finally:
            if self.timer:
                self.timer.labels(name).observe(monotonic() - start)

    def _lookup(self, query, original):
        start = monotonic()
        with self.breaker:
            if start < self.retry_at:
                raise SemanticUnavailable("Semantic circuit open")
            if self.retry_at:
                self.retry_at = start + 5
        tasks = [
            self.pool.submit(self.timed, name, model.search, text)
            for name, model, text in zip(
                ("bge", "multilingual"), self.channels, (query, original), strict=True
            )
        ]
        if self.titles:
            tasks.append(self.pool.submit(self.timed, "titles", self.titles.lookup, query))
        try:
            outputs = [f.result(timeout=max(0, start + self.budget - monotonic())) for f in tasks]
        except Exception as error:
            for task in tasks:
                task.cancel()
            with self.breaker:
                self.failures += 1
                if self.failures >= 3:
                    self.retry_at = monotonic() + 5
            raise SemanticUnavailable("Semantic retrieval unavailable") from error
        with self.breaker:
            self.failures = 0
            self.retry_at = 0
        vec, en = outputs[0]
        _, multi = outputs[1]
        from aislerank.ranking.pipeline import fuse

        channels = {"bge": en, "multilingual": multi}
        if self.titles:
            channels["tfidf"], channels["tower"] = outputs[2]
        if self.adaptive:
            from aislerank.retrieval.relations import classify

            target = classify(query)
            precise = target.brand or target.model
            limits = (
                (180, 60, 300, 60)
                if precise
                else (210, 210, 120, 60)
                if len(query.split()) >= 3
                else (180, 120, 210, 90)
            )
            channels = {
                k: dict(list(v.items())[:n])
                for (k, v), n in zip(channels.items(), limits, strict=False)
            }
        if getattr(self, "elastic", None):
            try:
                channels["elastic"] = self.elastic.lexical(self.catalog, query)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                raise SemanticUnavailable() from exc
        return vec, fuse(channels), channels

    def rerank(self, query, vec, head):
        if self.ranker and head:
            ids = np.asarray([row[0] - 1 for _, row in head], dtype=np.int64)
            docs = self.channels[0].index.reconstruct_batch(ids)
            x = np.asarray(
                [features(query, row[2], s) for (_, row), s in zip(head, docs @ vec, strict=True)]
            )
            if self.ranker.num_feature() == 15:
                from aislerank.ranking.group_rank import group_features

                x = group_features(query, [row[2] for _, row in head], x[:, 0])
            pred = self.ranker.predict(x, num_threads=1)
            head = [
                (score + 0.12 * float(p), row) for (score, row), p in zip(head, pred, strict=True)
            ]
        head.sort(key=lambda pair: (-pair[0], pair[1][0]))
        if self.remote and head:
            from aislerank.ranking.encoders import encode

            top = head[:50]
            try:
                scores = self.remote.infer(
                    "rank_cross",
                    q=np.asarray([encode(query, 8)] * len(top)),
                    d=np.asarray([encode(r[2], 20) for _, r in top]),
                ).ravel()
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                raise SemanticUnavailable() from exc
            head[:50] = sorted(
                [(s + 0.05 * float(p), row) for (s, row), p in zip(top, scores, strict=True)],
                key=lambda x: (-x[0], x[1][0]),
            )
        elif self.cross and head:
            import torch

            from aislerank.ranking.encoders import encode

            top = head[:50]
            with torch.inference_mode():
                scores = self.cross(
                    torch.tensor([encode(query, 8)] * len(top)),
                    torch.tensor([encode(row[2], 20) for _, row in top]),
                )
            head[:50] = sorted(
                [(s + 0.05 * float(p), row) for (s, row), p in zip(top, scores, strict=True)],
                key=lambda pair: (-pair[0], pair[1][0]),
            )
        return head
