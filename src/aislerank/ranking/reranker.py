"""Relevance features shared between training and serving."""

import re


def features(query, title, tfidf, bm25):
    q = set(re.findall(r"\w+", query.casefold()))
    words = re.findall(r"\w+", title.casefold())
    common = len(q.intersection(words))
    return [
        tfidf,
        bm25,
        common / max(1, len(q)),
        common / max(1, len(words)),
        int(query.casefold() in title.casefold()),
        len(words),
    ]


def quality(product):
    n = product.rating_number or 0
    return ((product.average_rating or 0) * n + 20 * 4) / (n + 20) if product.average_rating else 0


ACCESSORIES = {
    "guitar": r"strings?|stands?|straps?|picks?|cases?|bags?|cables?|capos?|tuners?|pedals?",
    "microphone": r"stands?|arms?|clips?|cables?|holders?|mounts?|windscreens?",
    "coffee maker": r"filters?|cartridges?|pods?|attachments?|replacement|paper",
    "refrigerator": r"filters?|holders?|trays?|replacement|cartridges?",
}


def accessory(query, title):
    for category, terms in ACCESSORIES.items():
        pattern = rf"\b(?:{terms})\b"
        if category in query and not re.search(pattern, query):
            head = re.split(r"\b(?:with|includes)\b", title.casefold(), maxsplit=1)[0]
            return bool(re.search(pattern, head))
    return False


def rerank(query, candidates, products):
    def key(c):
        p = products[c.row_index]
        coverage = features(query, p.title, 0, 0)[2]
        return (-coverage, accessory(query, p.title), -c.score, -quality(p), c.row_index)

    return sorted(candidates, key=key)
