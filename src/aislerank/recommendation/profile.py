"""Bounded history boost after hard constraints."""

import re
from collections import Counter


def tokens(title):
    return set(re.findall(r"[a-z0-9-]{3,}", title.lower())) - {"and", "with", "for", "the"}


def personalize(ranked, products, recent, by_id, strength=4):
    profile = Counter()
    for pos, item in enumerate(recent):
        if item in by_id:
            for token in tokens(products[by_id[item][0]].title):
                profile[token] += 1 / (pos + 1)

    def key(entry):
        rank, candidate = entry
        title = tokens(products[candidate.row_index].title)
        affinity = sum(profile[t] for t in title) / max(sum(profile.values()), 1)
        return rank - strength * affinity, rank

    return [c for _, c in sorted(enumerate(ranked), key=key)]
