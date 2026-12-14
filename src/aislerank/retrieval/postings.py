"""Immutable family features and lazy materialization for large result pages."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import log1p

import numpy as np


class Posting:
    def __init__(self, rows, quality):
        self.rows = rows
        self.quality = quality
        self.filtered = lru_cache(8)(self._filter)
        self.ids = np.array([r[0] for r in rows])
        self.offset = {r[0]: i for i, r in enumerate(rows)}
        self.titles = [r[2].casefold() for r in rows]
        self.trust = np.array([0.15 * quality(r[4], r[5]) for r in rows])
        self.pop = np.array([0.06 * min(log1p(r[5] or 0) / 10, 1) for r in rows])
        self.totals = Counter(r[1] for r in rows)
        self.unique = len(rows) == len(self.totals)
        self.soft = lru_cache(32)(self._soft)

    def _filter(self, required, excluded):
        if not required and not excluded:
            return self
        rows = [r for r in self.rows if r[7] & required == required and not r[7] & excluded]
        return Posting(rows, self.quality) if rows else None

    def _soft(self, words):
        return np.fromiter((sum(w in t for w in words) / len(words) for t in self.titles), float)

    def score(self, words, lexical, fusion):
        if lexical:
            bm = np.fromiter((lexical.get(i, 0.0) for i in self.offset), float)
            scores = self.soft(tuple(words)) + bm / (1 + bm)
        else:
            scores = self.soft(tuple(words)).copy()
        for key, weight in fusion.items():
            pos = self.offset.get(key)
            if pos is not None:
                scores[pos] += 0.35 * weight
        return scores + self.trust + self.pop


class Pages:
    def __init__(self, posting, scores, rerank, hit):
        self.posting = posting
        self.scores = scores
        self.hit = hit
        self.tail = None
        n = min(300, len(scores))
        cutoff = np.partition(scores, len(scores) - n)[len(scores) - n]
        best = np.flatnonzero(scores > cutoff)
        selected = np.concatenate([best, np.flatnonzero(scores == cutoff)[: n - len(best)]])
        selected = selected[np.lexsort((posting.ids[selected], -scores[selected]))]
        head = rerank([(float(scores[i]), posting.rows[i][:7]) for i in selected])
        self.head = [hit(row[0], row[1], score) for score, row in head]

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        if key < 0:
            key += len(self)
        if key < 0 or key >= len(self):
            raise IndexError(key)
        if key < len(self.head):
            return self.head[key]
        if self.tail is None:
            self.tail = np.lexsort((self.posting.ids, -self.scores))
        i = self.tail[key]
        row = self.posting.rows[i]
        return self.hit(row[0], row[1], float(self.scores[i]))


def load(db, quality):
    groups = defaultdict(list)
    for family, label, key, parent, title, price, rating, votes, flags in db.execute(
        "select family,label,d.id,parent,title,price,rating,votes,flags from links l join docs d on d.id=l.id order by d.id"
    ):
        groups[family, label].append((key, parent, title, price, rating, votes, 0.0, flags))
    return {k: Posting(rows, quality) for k, rows in groups.items()}
