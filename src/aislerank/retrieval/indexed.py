"""Disk-backed product discovery over a pinned catalog snapshot."""

import re
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from math import log1p
from threading import Lock, RLock
from time import perf_counter
from typing import NamedTuple

from aislerank.data.index import FLAGS, VERSION
from aislerank.retrieval.relations import FAMILIES, classify, match
from aislerank.schemas.catalog import Product


class Hit(NamedTuple):
    row_index: int
    product_id: str
    score: float


def terms(text):
    return list(dict.fromkeys(re.findall(r"[^\W_]+", text.casefold())))[:24]


def expression(words, operator="AND"):
    return f" {operator} ".join(f'"{w}"' for w in words)


def mask(attributes):
    value = 0
    for attr in attributes:
        value |= FLAGS[attr]
    return value


def quality(rating, votes):
    n = votes or 0
    return (((rating or 0) * n + 80) / (n + 20)) / 5 if rating else 0


@lru_cache(32768)
def rank_features(query, title, rating, votes):
    tokens = terms(query)
    words = set(terms(title))
    common = len(words.intersection(tokens))
    return (
        common / max(1, len(tokens)),
        float(query in title.casefold()),
        common / max(1, len(words)),
        quality(rating, votes),
        min(1, log1p(votes or 0) / 10),
    )


@lru_cache(8192)
def intent_evidence(family, title):
    text = title.casefold()
    if family == "guitar":
        return bool(
            match(
                "acoustic|electric|classical|dreadnought|solid body|beginner|concert|junior|cutaway",
                text,
            )
        )
    if family == "cleanser":
        return bool(match("facial|face|acne|makeup|pore|foaming", text))
    if family == "coffee maker":
        return bool(match("brew|drip|pour.?over|espresso|cup|cups|programmable", text))
    if family == "microphone":
        return bool(match("handheld|condenser|lavalier|karaoke|usb|dynamic|wireless", text))
    return False


def filter_titles(rows, target, words):
    if target.accessory == "coffee filter" and "paper" in words:
        rows = [
            row
            for row in rows
            if not match(
                "holders?|storage|racks?|dispensers?|reusable|paperless|mesh|steel|metal|cloth|charcoal|permanent|plastic|silicone|water filter|k-cup",
                row[2],
            )
        ]
    if target.accessory == "guitar accessory":
        specifics = [
            word.rstrip("s")
            for word in words
            if word.rstrip("s") in {"pick", "strap", "bag", "case", "amp", "capo", "tuner", "pedal"}
        ]
        if specifics:
            rows = [row for row in rows if all(match(word + "s?", row[2]) for word in specifics)]
    if target.accessory == "guitar fretwire":
        rows = [
            row
            for row in rows
            if match(r"fret[ -]?wires?", row[2])
            and not match(
                "benders?|bending|pliers?|tools?|pickup|pullers?|cutters?|files?|hammers?",
                row[2],
            )
        ]
    if "wig" in words:
        rows = [
            row
            for row in rows
            if match("wigs?", row[2])
            and not match(
                "caps?|stands?|holders?|clips?|tape|glue|adhesive|bands?|grip|brush|hanger|bags?",
                row[2].split(" with ")[0],
            )
        ]
    if "headphones" in words:
        rows = [
            row
            for row in rows
            if match("headphones?|earbuds?|headsets?|earphones?", row[2])
            and not match(
                "earpads?|ear pads?|cushions?|replacement|ear tips?|adapters?|cases?|stands?|cables?|neckband microphone",
                row[2],
            )
        ]
    if target.brand or target.model:
        rows = [
            row
            for row in rows
            if all(
                term.casefold() in row[2].casefold() and match(re.escape(term), row[2])
                for term in (target.brand, target.model)
                if term
            )
        ]
    return rows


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
        self.vector_recommendations = False
        self.retrieve = lru_cache(maxsize=48)(self._retrieve)
        self.fetch_lock = RLock()
        self.stage_timer = None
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

    def observe(self, name, start):
        if self.stage_timer:
            self.stage_timer.labels(name).observe(perf_counter() - start)

    def _cards(self, keys):
        if not keys:
            return ()
        with self.card_lock, self.connect() as db:
            rows = db.execute(
                "select id,body from payload where id in (" + ",".join("?" for _ in keys) + ")",
                keys,
            )
            by_id = {i: Product.model_validate_json(body) for i, body in rows}
        return tuple(by_id[k] for k in keys)

    def _product(self, index):
        with self.fetch_lock, self.connect() as db:
            return Product.model_validate_json(
                db.execute("select body from payload where id=?", (index,)).fetchone()[0]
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
            request.query if self.vectors and request.sort == "relevance" else "",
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
                    (expression(noun),),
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
        hits, labels = self.retrieve(intent, group, currency, budget, minimum, sort, original)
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
            return self.grouped(
                intent,
                request.group_id,
                request.currency,
                request.max_price,
                request.min_rating,
                request.sort,
                request.query
                if self.vectors and not lexical and request.sort == "relevance"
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
        for clause, value in [
            ("parent=?", group),
            ("currency=?", currency),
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
        vec = None
        fusion = {}
        quick = (
            sort == "relevance"
            and target.family
            and not (group or currency or budget is not None or minimum)
        )
        if quick:
            posting = self.filtered(
                target, tuple(words), mask(intent.required), mask(intent.excluded)
            )
            if not posting:
                return (), () if target.accessory else self.alternatives.get(target.family, ())
        if self.vectors and original:
            vec, fusion, channels = self.vectors.lookup(intent.query, original)
        self.observe("semantic", start)
        start = perf_counter()
        if quick:
            from aislerank.retrieval.postings import Pages

            if posting:
                modifiers = tuple(
                    w for w in words if w not in terms(target.accessory or target.family)
                )
                lexical = self.lexical(modifiers) if modifiers else {}
                self.observe("retrieve", start)
                start = perf_counter()
                scores = posting.score(words, lexical, fusion)
                self.observe("coarse", start)
                return Pages(
                    posting, scores, lambda head: self._fine(head, intent, target, vec, group), Hit
                ), ()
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
            params.append(expression(words))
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
                if anchor:
                    existing = {row[0] for row in rows}
                    keys = [
                        i
                        for i in fusion
                        if i not in existing
                        and i in channels["bge"]
                        and any(i in hits for name, hits in channels.items() if name != "bge")
                    ]
                    if keys:
                        clauses = [*hard, "d.id in (" + ",".join("?" for _ in keys) + ")"]
                        extra = db.execute(
                            "select d.id,parent,title,price,rating,votes,0.0 from docs d where "
                            + " AND ".join(clauses),
                            [*hard_params, *keys],
                        )
                        with self.fetch_lock:
                            rows.extend(row for row in extra if match(anchor, row[2].casefold()))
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
        def coarse(row):
            key, parent, title, price, rating, votes, bm = row
            normalized = title.casefold()
            soft = sum(w in normalized for w in words) / len(words)
            return (
                soft
                + bm / (1 + bm)
                + 0.35 * fusion.get(key, 0)
                + 0.15 * quality(rating, votes)
                + 0.06 * min(log1p(votes or 0) / 10, 1)
            )

        self.observe("retrieve", start)
        start = perf_counter()
        ordered = [(coarse(row), row) for row in rows]
        self.observe("coarse", start)
        if sort == "price_asc":
            ordered.sort(key=lambda pair: (pair[1][3], -pair[0], pair[1][0]))
        elif sort == "rating_desc":
            ordered.sort(key=lambda pair: (-(pair[1][4] or 0), -pair[0], pair[1][0]))
        else:
            ordered.sort(key=lambda pair: (-pair[0], pair[1][0]))
            ordered[:300] = self._fine(ordered[:300], intent, target, vec, group)
        return tuple(Hit(row[0], row[1], score) for score, row in ordered), tuple(
            name for name, _ in alternatives.most_common(4)
        )

    def _fine(self, ordered, intent, target, vec, group):
        start = perf_counter()
        head = []
        for score, row in ordered:
            _, _, title, _, rating, votes, _ = row
            vector = rank_features(intent.query, title, rating, votes)
            cover, phrase, precision, trust, popularity = vector
            bonus = intent_evidence(target.family, title) and not target.accessory
            fine = (
                0.25 * score
                + 0.35 * cover
                + 0.06 * phrase
                + 0.04 * precision
                + 0.18 * trust
                + 0.12 * popularity
                + 0.18 * bonus
            )
            if self.weights:
                fine += 0.05 * sum(a * b for a, b in zip(vector, self.weights, strict=True))
            head.append((fine, row))
        unique = []
        repeated = []
        seen = set()
        if vec is not None:
            head = self.vectors.rerank(intent.query, vec, head)
        else:
            head.sort(key=lambda pair: (-pair[0], pair[1][0]))
        self.observe("fine", start)
        start = perf_counter()
        for pair in head:
            title = " ".join(pair[1][2].lower().split())
            if title in seen and not group:
                repeated.append(pair)
            else:
                seen.add(title)
                unique.append(pair)
        self.observe("rerank", start)
        return unique + repeated

    def recommend(self, recent, limit, mode):
        if (
            (self.vector_recommendations or self.segment)
            and self.vectors
            and mode in ("hybrid", "segment")
        ):
            from aislerank.recommendation.fusion import recommend

            with self.connect() as db:

                def edges(seed):
                    return db.execute("select item,weight from neighbors where seed=?", (seed,))

                def similar(seed):
                    row = db.execute(
                        "select id from docs where parent=? order by id limit 1", (seed,)
                    ).fetchone()
                    if row:
                        for key, _ in self.vectors.channels[0].neighbors(row[0], 20):
                            yield db.execute(
                                "select parent from docs where id=?", (key,)
                            ).fetchone()[0]

                popular = (
                    r[0]
                    for r in db.execute(
                        "select parent from docs order by votes desc,rating desc,id"
                    )
                )
                if self.segment and mode == "segment":
                    from aislerank.recommendation.segments import recommend as learned

                    model, counts = self.segment
                    if 2 <= len(recent) <= 5:
                        parents = learned(model, recent, edges, similar, counts, limit)
                    else:
                        from itertools import chain, islice

                        graph = Counter()
                        for j, seed in enumerate(recent[:6]):
                            for parent, weight in edges(seed):
                                graph[parent] += weight / (j + 1)
                        seen = set(recent)
                        ordered = sorted(graph, key=lambda k: (-graph[k], k))
                        parents = list(
                            islice(
                                (
                                    p
                                    for p in chain(ordered, (i for i in counts if i not in graph))
                                    if p not in seen
                                ),
                                limit,
                            )
                        )
                else:
                    parents = recommend(recent, edges, similar, popular, limit)
                keys = [
                    db.execute(
                        "select id from docs where parent=? order by id limit 1", (p,)
                    ).fetchone()[0]
                    for p in parents
                ]
            return [self[i] for i in keys]
        seen = set(recent)
        scores = Counter()
        with self.connect() as db:
            seeds = recent[:4] if mode == "multi_interest" else recent[:6]
            pools = []
            for position, seed in enumerate(seeds):
                previous = scores.copy()
                decay = 1 / (1 + position)
                for item, weight in db.execute(
                    "select item,weight from neighbors where seed=?", (seed,)
                ):
                    scores[item] += weight * decay
                if mode != "itemcf":
                    row = db.execute(
                        "select title from docs where parent=? order by id limit 1", (seed,)
                    ).fetchone()
                    if row:
                        tokens = [
                            w
                            for w in terms(row[0])
                            if len(w) >= 4 and w not in {"with", "from", "pack", "inch", "made"}
                        ][:4]
                        if tokens:
                            query = " OR ".join("title:" + expression([w]) for w in tokens)
                            hits = db.execute(
                                "select parent from words join docs on docs.id=words.rowid where words match ? order by rank limit 24",
                                (query,),
                            )
                            for rank, (item,) in enumerate(hits):
                                scores[item] += 0.15 * decay / (rank + 1)
                if mode == "multi_interest":
                    pools.append([item for item, _ in (scores - previous).most_common(limit)])
            if pools:
                from itertools import zip_longest

                scores = Counter()
                for rank, items in enumerate(zip_longest(*pools)):
                    for item in items:
                        if item is not None:
                            scores.setdefault(item, 1 / (rank + 1))
            popular = db.execute("select parent from docs order by votes desc,rating desc,id")
            choices = []
            from itertools import chain

            for parent in chain((key for key, _ in scores.most_common()), (p for (p,) in popular)):
                if parent in seen:
                    continue
                seen.add(parent)
                row = db.execute(
                    "select id from docs where parent=? order by id limit 1", (parent,)
                ).fetchone()
                if row:
                    choices.append(row[0])
                if len(choices) == limit:
                    break
        return [self[i] for i in choices]
