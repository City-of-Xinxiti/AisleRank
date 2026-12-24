"""Disk-backed product discovery over a pinned catalog snapshot."""

import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from threading import Lock, RLock
from time import perf_counter

from aislerank.data.catalog import AMAZON_USD_SOURCES, historical_price
from aislerank.data.index import VERSION
from aislerank.evaluation.funnel import active, stage
from aislerank.ranking.pipeline import (
    Hit,
    SearchContext,
    coarse_rank,
    diversify,
    expression,
    filter_titles,
    fine_rank,
    mask,
    quality,
    terms,
)
from aislerank.ranking.pipeline import rank_features as rank_features
from aislerank.recommendation.indexed import recommend
from aislerank.retrieval.relations import FAMILIES, classify, match
from aislerank.schemas.catalog import Product

# Earlier snapshots store the original currency in both docs and payload.
PRICE_CURRENCY = (
    "CASE WHEN currency IS NULL AND price IS NOT NULL AND source IN ("
    + ",".join("?" for _ in AMAZON_USD_SOURCES)
    + ") THEN 'USD' ELSE currency END"
)


TITLE_ALIASES = {
    "refrigerator": 'title:("refrigerator" OR "fridge")',
    "fridge": 'title:("refrigerator" OR "fridge")',
    "washer": 'title:("washer" OR "washing machine")',
    "oven": 'title:"oven"',
    "headphones": 'title:("headphones" OR "earphones" OR "earbuds" OR "headset")',
}


def catalog_expression(words):
    # Match product names in titles and modifiers in both FTS fields.
    return " AND ".join(TITLE_ALIASES.get(word) or expression([word]) for word in words)


class Indexed:
    def __init__(self, path, weights=None):
        self.uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            version, self.catalog_id, self.count = db.execute("select * from manifest").fetchone()
        if version != VERSION or self.count <= 0:
            raise ValueError("Invalid index version or size")
        from aislerank.retrieval.postings import load

        with self.connect() as db:
            self.postings = load(db, quality)
            self.price_currencies = [
                row[0]
                for row in db.execute(
                    f"SELECT DISTINCT {PRICE_CURRENCY} FROM docs WHERE price IS NOT NULL ORDER BY 1",
                    AMAZON_USD_SOURCES,
                )
                if row[0] is not None
            ]
        self.lexical = lru_cache(32)(self._lexical)
        self.filtered = lru_cache(48)(self._posting)
        self.card_lock = Lock()
        self.alternatives = {}
        with self.connect() as db:
            for family in FAMILIES:
                self.alternatives[family] = tuple(
                    r[0]
                    for r in db.execute(
                        "select label from links where family=? and label<>'' group by label order by count(*) desc,label limit 4",
                        (family,),
                    )
                )
        self.modifiers = {}
        self.nouns = {}
        self.flights = [Lock() for _ in range(128)]
        self.weights = weights
        self.vectors = None
        self.matching = None
        self.vector_recommendations = False
        self.retrieve = lru_cache(maxsize=48)(self._retrieve)
        self.fetch_lock = RLock()
        self.stage_timer = None
        self.channel_counts = None
        self.segment = None
        self.grouped = lru_cache(maxsize=48)(self._grouped)
        self.cards = lru_cache(128)(self._cards)
        self.product = lru_cache(maxsize=512)(self._product)

    def connect(self):
        db = sqlite3.connect(self.uri, uri=True)
        if db.execute("select catalog from manifest").fetchone()[0] != self.catalog_id:
            db.close()
            raise sqlite3.OperationalError("Catalog version changed")
        return closing(db)

    def _cards(self, keys):
        if not keys:
            return ()
        with self.card_lock, self.connect() as db:
            rows = db.execute(
                "select id,body from payload where id in (" + ",".join("?" for _ in keys) + ")",
                keys,
            )
            by_id = {i: historical_price(Product.model_validate_json(body)) for i, body in rows}
        return tuple(by_id[k] for k in keys)

    def _product(self, index):
        with self.fetch_lock, self.connect() as db:
            return historical_price(
                Product.model_validate_json(
                    db.execute("select body from payload where id=?", (index,)).fetchone()[0]
                )
            )

    def __getitem__(self, index):
        return self.product(index)

    def indices(self, parent):
        with self.connect() as db:
            return [
                i
                for (i,) in db.execute("select id from docs where parent=? order by id", (parent,))
            ]

    def search(self, intent, request):
        return self.retrieve(
            intent,
            request.group_id,
            request.currency,
            request.max_price,
            request.min_rating,
            request.sort,
            request.query
            if (self.vectors or self.matching) and request.sort == "relevance"
            else "",
        )

    def prepare(self):
        from aislerank.retrieval.query import ATTRS, TERMS
        from aislerank.retrieval.relations import BRANDS

        known = set(BRANDS)
        nouns = set()
        for value in TERMS.values():
            target = classify(value)
            if (
                not target.family
                and value not in ATTRS
                and value.split()[-1]
                in {
                    "headphones",
                    "wig",
                    "speaker",
                    "perfume",
                    "conditioner",
                    "filter",
                    "shampoo",
                    "lipstick",
                }
            ):
                nouns.add(tuple(terms(value)))
            known.update(set(terms(value)) - set(terms(target.accessory or target.family)))
        in_family = set().union(*(set(post.offset) for post in self.postings.values()))
        with self.connect() as db:
            for noun in sorted(nouns):
                self.nouns[noun] = db.execute(
                    """select d.id,parent,d.title,price,rating,votes,-bm25(words,6.0,1.0)
                  from words join docs d on d.id=words.rowid where words match ?""",
                    (catalog_expression(noun),),
                ).fetchall()
            for word in sorted(known):
                hits = db.execute(
                    "SELECT rowid,-bm25(words,6,1) FROM words WHERE words MATCH ?",
                    (expression([word]),),
                )
                self.modifiers[word] = {i: score for i, score in hits if i in in_family}

    def _posting(self, target, words, required, excluded):
        from aislerank.retrieval.postings import Posting

        if target.accessory.endswith("accessory") or target.accessory == "coffee replacement":
            rows = [
                r
                for (family, label), posting in self.postings.items()
                if family == target.family and label
                for r in posting.rows
            ]
            rows.sort(key=lambda r: r[0])
            posting = None
        else:
            label = FAMILIES[target.family][1][target.accessory][1] if target.accessory else ""
            posting = self.postings.get((target.family, label))
            if not posting:
                return None
            rows = posting.rows
        if active.get():
            stage("family", ((0, r) for r in rows))
        kept = filter_titles(rows, target, words)
        if not kept:
            return None
        if posting is None or kept is not rows:
            posting = Posting(kept, quality)
        return posting.filtered(required, excluded)

    def _lexical(self, modifiers):
        if all(w in self.modifiers for w in modifiers):
            out = Counter()
            for w in modifiers:
                out.update(self.modifiers[w])
            return out
        with self.fetch_lock, self.connect() as db:
            return dict(
                db.execute(
                    "SELECT rowid,-bm25(words,6,1) FROM words WHERE words MATCH ?",
                    (expression(modifiers, "OR"),),
                )
            )

    def _grouped(self, intent, group, currency, budget, minimum, sort, original, cap):
        hits, labels = (self._retrieve if active.get() else self.retrieve)(
            intent, group, currency, budget, minimum, sort, original
        )
        if hasattr(hits, "posting") and hits.posting.unique:
            return hits, labels, hits.posting.totals, hits
        totals = Counter()
        visible = []
        for hit in hits:
            totals[hit.product_id] += 1
            if group or totals[hit.product_id] <= cap:
                visible.append(hit)
        return hits, labels, totals, visible

    def page_candidates(self, intent, request, lexical=False):
        with self.flights[hash(intent) % 128]:
            return (self._grouped if active.get() else self.grouped)(
                intent,
                request.group_id,
                request.currency,
                request.max_price,
                request.min_rating,
                request.sort,
                request.query
                if (self.vectors or self.matching) and not lexical and request.sort == "relevance"
                else "",
                request.per_group_limit,
            )

    def _retrieve(self, intent, group, currency, budget, minimum, sort, original=""):
        target = classify(intent.query)
        words = terms(intent.query)
        if not words:
            return (), ()
        filters = []
        params = []
        if currency is not None:
            filters.append(PRICE_CURRENCY + "=?")
            params.extend((*AMAZON_USD_SOURCES, currency))
        for clause, value in [
            ("parent=?", group),
            ("price<=?", budget),
            ("rating>=?", minimum),
        ]:
            if value is not None:
                filters.append(clause)
                params.append(value)
        if sort == "price_asc":
            filters.append("price is not null")
        if intent.required:
            filters.append("(flags & ?)=?")
            params.extend([mask(intent.required)] * 2)
        if intent.excluded:
            filters.append("(flags & ?)=0")
            params.append(mask(intent.excluded))
        start = perf_counter()
        ctx = SearchContext(intent, target, group)
        fusion = {}
        quick = (
            sort == "relevance"
            and target.family
            and not (group or currency or budget is not None or minimum)
        )
        if quick:
            posting = (self._posting if active.get() else self.filtered)(
                target, tuple(words), mask(intent.required), mask(intent.excluded)
            )
            if not posting:
                return (), () if target.accessory else self.alternatives.get(target.family, ())
        if (self.vectors or self.matching) and original:
            channels = {}
            if self.vectors:
                ctx.vector, fusion, channels = self.vectors.lookup(intent.query, original)
            if self.matching:
                from aislerank.ranking.pipeline import fuse

                channels = {**channels, **self.matching.search(intent.query)}
                fusion = fuse(channels)
            ctx.trace.channels = {name: len(hits) for name, hits in channels.items()}
            if active.get():
                for name, hits in channels.items():
                    stage(
                        name,
                        (
                            Hit(key, self.product(key).product_id, fusion.get(key, 0))
                            for key in hits
                        ),
                    )
                stage(
                    "semantic_fusion",
                    (
                        Hit(key, self.product(key).product_id, value)
                        for key, value in fusion.items()
                    ),
                )
        ctx.trace.stages["semantic"] = perf_counter() - start
        start = perf_counter()
        if quick:
            from aislerank.retrieval.postings import Pages

            if posting:
                modifiers = tuple(
                    w for w in words if w not in terms(target.accessory or target.family)
                )
                lexical = self.lexical(modifiers) if modifiers else {}
                ctx.trace.stages["retrieve"] = perf_counter() - start
                start = perf_counter()
                if active.get():
                    stage("filtered_posting", ((0, r) for r in posting.rows))
                scores = posting.score(words, lexical, fusion)
                ctx.trace.stages["coarse"] = perf_counter() - start
                return Pages(posting, scores, lambda head: self._fine(head, ctx), Hit), ()
        hard = list(filters)
        hard_params = list(params)
        alternatives = Counter()
        source = "docs d"
        lexical = "0.0"
        if target.family:
            source = "links l JOIN docs d ON d.id=l.id"
            filters.append("l.family=?")
            params.append(target.family)
            if not target.accessory:
                filters.append("l.label=''")
            elif (
                not target.accessory.endswith("accessory")
                and target.accessory != "coffee replacement"
            ):
                filters.append("l.label=?")
                params.append(FAMILIES[target.family][1][target.accessory][1])
            else:
                filters.append("l.label<>''")
        else:
            source = "words JOIN docs d ON d.id=words.rowid"
            lexical = "-bm25(words,6.0,1.0)"
            filters.append("words MATCH ?")
            params.append(catalog_expression(words))
        sql = (
            f"SELECT d.id,parent,d.title,price,rating,votes,{lexical} FROM {source} WHERE "
            + " AND ".join(filters)
        )
        with self.connect() as db:
            # Serialize SQLite row conversion, which reacquires the GIL per row.
            with self.fetch_lock:
                if not hard and tuple(words) in self.nouns:
                    rows = self.nouns[tuple(words)].copy()
                elif (
                    target.family
                    and not hard
                    and not target.accessory.endswith("accessory")
                    and target.accessory != "coffee replacement"
                ):
                    key = (
                        target.family,
                        FAMILIES[target.family][1][target.accessory][1] if target.accessory else "",
                    )
                    rows = [r[:7] for r in self.postings[key].rows] if key in self.postings else []
                else:
                    rows = db.execute(sql, params).fetchall()
            if fusion and not target.family:
                anchors = {
                    "headphones": r"headphones?|earbuds?|headsets?|earphones?",
                    "wig": r"wigs?",
                    "shampoo": r"shampoos?",
                    "lipstick": r"lipsticks?",
                    "perfume": r"perfumes?|fragrances?",
                    "conditioner": r"conditioners?",
                    "speaker": r"speakers?",
                }
                anchor = next((anchors[w] for w in words if w in anchors), None)
                if anchor or self.matching:
                    existing = {row[0] for row in rows}
                    keys = [
                        i
                        for i in fusion
                        if i not in existing
                        and (
                            (
                                i in channels.get("bge", {})
                                and any(
                                    i in hits for name, hits in channels.items() if name != "bge"
                                )
                            )
                            or any(i in channels.get(k, {}) for k in ("splade", "colbert"))
                        )
                    ]
                    if keys:
                        clauses = [*hard, "d.id in (" + ",".join("?" for _ in keys) + ")"]
                        extra = db.execute(
                            "select d.id,parent,title,price,rating,votes,0.0 from docs d where "
                            + " AND ".join(clauses),
                            [*hard_params, *keys],
                        )
                        with self.fetch_lock:
                            rows.extend(
                                row
                                for row in extra
                                if (
                                    match(anchor, row[2].casefold())
                                    if anchor
                                    else any(w in row[2].casefold() for w in words)
                                )
                            )
            if active.get():
                stage("sql_recall", ((r[6], r) for r in rows))
            rows = filter_titles(rows, target, words)
            if target.family and rows:
                # Fuse matching title/detail evidence into the family posting list.
                modifiers = [w for w in words if w not in terms(target.accessory or target.family)]
                if modifiers:
                    hits = self.lexical(tuple(modifiers))
                    rows = [(*row[:-1], hits.get(row[0], 0.0)) for row in rows]
            if not rows and target.family and not target.accessory and not group:
                alternatives.update(
                    dict(
                        db.execute(
                            "select label,count(*) from links where family=? and label<>'' group by label",
                            (target.family,),
                        )
                    )
                )

        # Filtered family postings and text evidence share the final scoring stage.
        ctx.trace.stages["retrieve"] = perf_counter() - start
        start = perf_counter()
        if active.get():
            stage("filters", ((r[6], r) for r in rows))
        ordered = [(coarse_rank(row, words, fusion), row) for row in rows]
        ctx.trace.stages["coarse"] = perf_counter() - start
        if sort == "price_asc":
            ordered.sort(key=lambda pair: (pair[1][3], -pair[0], pair[1][0]))
        elif sort == "rating_desc":
            ordered.sort(key=lambda pair: (-(pair[1][4] or 0), -pair[0], pair[1][0]))
        else:
            ordered.sort(key=lambda pair: (-pair[0], pair[1][0]))
            ordered[:300] = self._fine(ordered[:300], ctx)
        if sort != "relevance":
            ctx.trace.emit(self.stage_timer, self.channel_counts)
        return tuple(Hit(row[0], row[1], score) for score, row in ordered), tuple(
            name for name, _ in alternatives.most_common(4)
        )

    def _fine(self, ordered, ctx):
        start = perf_counter()

        stage("coarse_head", ordered)
        head = fine_rank(ordered, ctx, self.weights, self.vectors)
        ctx.trace.stages["fine"] = perf_counter() - start
        start = perf_counter()
        stage("fine", head)
        result = diversify(head, ctx.group)
        ctx.trace.stages["rerank"] = perf_counter() - start
        ctx.trace.emit(self.stage_timer, self.channel_counts)
        stage("rerank", result)
        return result

    recommend = recommend
