"""Pure ranking stages shared by SQLite postings and external recall."""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from math import log1p
from typing import NamedTuple

from aislerank.data.index import FLAGS
from aislerank.retrieval.query import Intent as QueryIntent
from aislerank.retrieval.relations import Target, match


class FeatureVector(NamedTuple):
    coverage: float
    phrase: float
    precision: float
    trust: float
    popularity: float


@dataclass
class PipelineTrace:
    stages: dict[str, float] = field(default_factory=dict)
    channels: dict[str, int] = field(default_factory=dict)

    def emit(self, timer, counts):
        if timer:
            for stage, duration in self.stages.items():
                timer.labels(stage).observe(duration)
        if counts:
            for name, count in self.channels.items():
                counts.labels(name).observe(count)


@dataclass
class SearchContext:
    intent: QueryIntent
    target: Target
    group: str | None
    vector: object = None
    trace: PipelineTrace = field(default_factory=PipelineTrace)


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
    return FeatureVector(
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


def coarse_rank(row, words, fusion):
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


def fine_rank(ordered, ctx, weights, vectors):
    intent, target = ctx.intent, ctx.target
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
        if weights:
            fine += 0.05 * sum(a * b for a, b in zip(vector, weights, strict=True))
        head.append((fine, row))

    if ctx.vector is not None:
        return vectors.rerank(intent.query, ctx.vector, head)
    return sorted(head, key=lambda pair: (-pair[0], pair[1][0]))


def diversify(head, group):
    unique, repeated, seen = [], [], set()
    for pair in head:
        title = " ".join(pair[1][2].lower().split())
        if title in seen and not group:
            repeated.append(pair)
        else:
            seen.add(title)
            unique.append(pair)

    return unique + repeated


def fuse(channels):
    votes = {}
    for channel in channels.values():
        for rank, key in enumerate(channel):
            votes[key] = votes.get(key, 0) + 60 / (60 + rank)
    return votes
