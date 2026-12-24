"""Mine repeated reformulations from attributed search lists."""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from uuid import uuid4

from aislerank.retrieval.relations import FAMILIES, OPTIONS, classify


def normalize(q):
    return " ".join(q.casefold().split())


def mine(rows, minimum=3):
    hot = defaultdict(set)
    changes = defaultdict(set)
    last = {}
    issues = Counter()
    for user, stamp, raw, empty, success in rows:
        q = normalize(raw)
        if not re.fullmatch(r"[a-z一-鿿 ]{2,48}", q):
            last.pop(user, None)
            continue
        hot[q].add(user)
        if empty:
            issues["zero"] += 1
        if not success and not empty:
            issues["no_action"] += 1
        if success and user in last:
            t, old = last[user]
            if old != q and 0 < stamp - t <= 300:
                changes[old, q].add(user)
        if success:
            last.pop(user, None)
        else:
            last[user] = stamp, q
    rules = {}
    candidates = []
    for (old, new), users in sorted(changes.items(), key=lambda x: (-len(x[1]), x[0])):
        if len(users) < minimum:
            continue
        a, b = classify(old), classify(new)
        close = SequenceMatcher(None, old, new).ratio() >= 0.8
        if a.accessory != b.accessory or (a.family and b.family and a.family != b.family):
            issues["accessory" if a.accessory != b.accessory else "family"] += len(users)
            continue
        candidates.append([old, new, len(users), "spelling" if close else "synonym"])
        if (
            (close or (a.family and a.family == b.family and not a.accessory))
            and a.brand == b.brand
            and not set(old.split()).intersection({"no", "without", "except", "not"})
        ):
            rules.setdefault(old, new)
    public = (
        set(OPTIONS) | set(FAMILIES) | {name for _, edges in FAMILIES.values() for name in edges}
    )
    return dict(
        rules=rules,
        candidates=candidates,
        issues=dict(issues),
        hot=[
            q
            for q in sorted(hot, key=lambda x: (-len(hot[x]), x))
            if len(hot[q]) >= minimum and q in public
        ][:100],
    )


def export(db, catalog, output):
    from sqlalchemy import text

    rows = db.execute(
        text("""select visitor,extract(epoch from created),query,jsonb_array_length(cards)=0,
    exists(select from rank_activity a where a.request=l.id and a.visitor=l.visitor and a.ad_id is null
    and kind in ('click','cart','favorite') and received<=extract(epoch from l.created)+600)
    from rank_lists l where catalog=:c and query is not null and created between now()-interval '30 days' and now()-interval '10 minutes'
    order by created,id"""),
        dict(c=catalog),
    )
    data = dict(catalog=catalog, **mine(rows))
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(f".{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(output)


if __name__ == "__main__":
    from aislerank.data.shared import connect

    parser = argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with connect(os.environ["RANK_POSTGRES_DSN"]).connect() as db:
        export(db, args.catalog, args.output)
