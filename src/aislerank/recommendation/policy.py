"""Point-in-time profiles, optional recall and bounded exploration."""

import hashlib
import json
import math
import random
import time
from collections import Counter

import numpy as np


def identity(products):
    h = hashlib.sha256()
    for p in products:
        h.update(p.model_dump_json().encode() + b"\n")
    return "catalog-" + h.hexdigest()[:16]


def fields(p, activity, affinity):
    values = (
        p.product_id,
        p.source.dataset,
        p.currency,
        int(math.log2(1 + (p.price or 0))),
        int((p.average_rating or 0) * 2),
        int(math.log2(1 + (p.rating_number or 0))),
        int(activity * 10),
        int(affinity * 10),
        p.title.split()[0].lower(),
        bool(p.images),
    )
    return [
        i * 1024
        + int.from_bytes(hashlib.blake2s(str(v).encode(), digest_size=2).digest(), "big") % 1024
        for i, v in enumerate(values)
    ]


def predict(model, rows):
    w = model["weights"]
    x = w["embed.weight"][rows].reshape(len(rows), -1)

    def linear(name, z):
        return z @ w[name + ".weight"].T + w[name + ".bias"]

    h = np.stack([np.maximum(0, linear(f"experts.{i}.0", x)) for i in range(4)], 1)
    result = []
    for i in range(4 if "heads.3.bias" in w else 2):
        if model["kind"] in {"mmoe", "ple"}:
            g = linear(f"gates.{i}", x)
            if model["kind"] == "ple" and i < 2:
                g[:, 1 - i] = -np.inf
            g = np.exp(g - g.max(axis=1, keepdims=True))
            hidden = (h * (g / g.sum(axis=1, keepdims=True))[:, :, None]).sum(1)
        else:
            hidden = h[:, i if model["kind"] == "separate" else 0]
        result.append(1 / (1 + np.exp(-np.clip(linear(f"heads.{i}", hidden).ravel(), -50, 50))))
    click, joint = result[:2]
    result[1] = joint * click if model["kind"] == "esmm" else np.minimum(click, joint)
    return tuple(result)


def history(events, now):
    seen = set()
    weights = Counter()
    hours = Counter()
    for event in events:
        key, item, kind, ts, received = event
        if (
            key in seen
            or max(ts, received) > now
            or ts < now - 90 * 86400
            or received >= ts // 3600 * 3600 + 4200
        ):
            continue
        seen.add(key)
        if ts // 3600 == now // 3600:
            hours[kind] += 1
        if kind != "impression":
            weights[item] += {"favorite": 2, "cart": 3, "purchase": 4}.get(kind, 1) * 2 ** (
                (ts - now) / (14 * 86400)
            )
    return weights, min(1, hours["click"] / max(1, hours["impression"]))


def profile(store, user, now):
    if hasattr(store, "engine"):
        from sqlalchemy import text

        with store.engine.connect() as db:
            rows = db.execute(
                text("""select id,item,kind,ts,received from rank_activity where visitor=:u and origin=:o
              and ts between :start and :t and received<=:t order by ts desc limit 2000"""),
                dict(u=user, o=store.origin, start=now - 90 * 86400, t=now),
            ).all()
    else:
        from contextlib import closing

        with closing(store.connect()) as db:
            rows = db.execute(
                """select id,item,kind,ts,coalesce(received,ts) from events left join event_context using(id)
            where user=? and ts between ? and ? and coalesce(received,ts)<=? order by ts desc limit 2000""",
                (user, now - 90 * 86400, now, now),
            ).fetchall()
    return history(rows, now)


def counts(store, ids, now):
    if hasattr(store, "engine"):
        from sqlalchemy import text

        with store.engine.connect() as db:
            rows = db.execute(
                text("""select item,count(distinct (visitor,request,position)) filter(where kind='impression'),
            count(distinct (visitor,request,position)) filter(where kind='click') from rank_activity
            where item=any(:ids) and ad_id is null and ts between :start and :t and received<=:t and origin=:o group by item"""),
                dict(ids=ids, start=now - 30 * 86400, t=now, o=store.origin),
            )
            return {item: (n, min(n, c)) for item, n, c in rows}
    from contextlib import closing

    with closing(store.connect()) as db:
        rows = db.execute(
            f"""select item,sum(shown),sum(clicked*shown) from
        (select item,max(kind='impression') shown,max(kind='click') clicked from events
        where item in ({",".join("?" for _ in ids)}) and ts between ? and ? group by item,user,request,position) group by item""",
            (*ids, now - 30 * 86400, now),
        )
        return {item: (n, c) for item, n, c in rows}


def explore(items, limit, stats, policy, seed):
    if policy == "off" or len(items) <= limit or limit < 3:
        return items[:limit]
    rng = random.Random(seed)
    slot = max(2, limit - 1)
    total = sum(n for n, _ in stats.values())

    def value(p):
        n, c = stats.get(p.product_id, (0, 0))
        if policy == "ucb":
            return (c + 1) / (n + 2) + math.sqrt(2 * math.log(total + 2) / (n + 1))
        return rng.betavariate(c + 1, n - c + 1)

    pool = [p for p in items[slot:] if stats.get(p.product_id, (0, 0))[0] < 20] or items[slot:]
    return items[:slot] + [max(pool, key=value)]


class Policy:
    def __init__(self, settings):
        self.settings = settings
        self.catalog_alias = ""
        self.generated = (
            json.loads(settings.generative_path.read_text()) if settings.generative_path else {}
        )
        self.graph = (
            json.loads(settings.graph_rec_path.read_text()) if settings.graph_rec_path else {}
        )
        self.model = (
            json.loads(settings.multitask_path.read_text()) if settings.multitask_path else {}
        )
        if self.model:
            self.model["weights"] = {
                k: np.asarray(v, dtype=np.float32) for k, v in self.model["weights"].items()
            }
        self.enabled = bool(
            self.model
            or self.generated
            or self.graph
            or settings.realtime_profile
            or settings.explore != "off"
        )
        self.suffix = ""
        if self.enabled:
            h = hashlib.sha256(
                str(
                    (
                        settings.explore,
                        settings.realtime_profile,
                        settings.dwell_weight,
                        settings.revenue_weight,
                    )
                ).encode()
            )
            for path in (
                settings.multitask_path,
                settings.generative_path,
                settings.graph_rec_path,
            ):
                if path:
                    h.update(path.read_bytes())
            self.suffix = "-" + h.hexdigest()[:10]

    def rank(self, service, user, recent, candidates, limit):
        now = int(time.time())

        def lookup(pid):
            if service._recommender:
                return service._recommender.catalog.get(pid)
            indices = service._retriever.indices(pid)
            return service._products[indices[0]] if indices else None

        weights = Counter()
        activity = 0
        if self.settings.realtime_profile or self.model:
            weights, activity = profile(service.feedback, user, now)
            if service.features:
                live = service.features.activity(user)
                if live is not None:
                    activity = live
        affinity = Counter()
        for pid, w in weights.most_common(30):
            if p := lookup(pid):
                affinity[p.source.dataset] += w
        for pid in recent[:5]:
            if p := lookup(pid):
                affinity[p.source.dataset] += 1
        total = sum(affinity.values()) or 1
        pool = {p.product_id: p for p in candidates}
        scores = {pid: 1 / (10 + i) for i, pid in enumerate(pool)}
        seen = set(recent)
        if service._recommender:
            seen.update(service._recommender.history.get(user, ()))
        if self.settings.explore != "off":
            # Rotate a small set of catalog entries into the exploration pool.
            digest = int.from_bytes(
                hashlib.blake2s(f"{user}:{now // 3600}".encode(), digest_size=8).digest(), "big"
            )
            count = service.record_count
            if count:
                start = digest % count
                if service._recommender:
                    fresh = [service._products[(start + i) % count] for i in range(min(20, count))]
                else:
                    fresh = service._retriever.cards(
                        tuple((start + i) % count + 1 for i in range(min(20, count)))
                    )
                for p in fresh:
                    if (
                        p.product_id not in seen
                        and p.product_id not in pool
                        and (not affinity or affinity[p.source.dataset] > 0)
                    ):
                        pool[p.product_id] = p
                        scores[p.product_id] = 0
        catalogs = {service._catalog_id, self.catalog_alias}
        for channel in (self.generated, self.graph):
            if channel.get("catalog") not in catalogs:
                continue
            for seed in recent[:3]:
                for i, pid in enumerate(channel["neighbors"].get(seed, [])[:20]):
                    if pid in seen:
                        continue
                    p = pool.get(pid) or lookup(pid)
                    if p:
                        pool[pid] = p
                        scores[pid] = scores.get(pid, 0) + 0.55 / (10 + i)
        if not pool:
            return []
        if self.settings.realtime_profile:
            for pid, p in pool.items():
                scores[pid] += 0.025 * (1 + activity) * affinity[p.source.dataset] / total
        if self.model.get("catalog") in catalogs:
            click, joint, *values = predict(
                self.model,
                [fields(p, activity, affinity[p.source.dataset] / total) for p in pool.values()],
            )
            for pid, c, j in zip(pool, click, joint, strict=True):
                scores[pid] += 0.02 * c + 0.01 * j
            if values:
                for pid, dwell, revenue in zip(pool, *values, strict=True):
                    scores[pid] += (
                        self.settings.dwell_weight * dwell * bool(self.model.get("dwell_observed"))
                        + self.settings.revenue_weight * revenue
                    )
        if self.settings.explore != "off" and not seen:
            for pid, p in pool.items():
                scores[pid] += 0.002 * math.log1p(p.rating_number or 0)
        ordered = sorted(pool.values(), key=lambda p: -scores[p.product_id])
        if self.settings.explore == "off":
            return ordered
        stats = counts(service.feedback, list(pool), now)
        return explore(
            ordered,
            limit,
            stats,
            self.settings.explore,
            f"{user}:{now // 3600}:{sum(v[0] for v in stats.values())}",
        )
