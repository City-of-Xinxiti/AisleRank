from collections import Counter

from aislerank.ranking.pipeline import expression, terms


def recommend(index, recent, limit, mode):
    if (
        (index.vector_recommendations or index.segment)
        and index.vectors
        and mode in ("hybrid", "segment")
    ):
        from aislerank.recommendation.fusion import recommend

        with index.connect() as db:

            def edges(seed):
                return db.execute("select item,weight from neighbors where seed=?", (seed,))

            def similar(seed):
                row = db.execute(
                    "select id from docs where parent=? order by id limit 1", (seed,)
                ).fetchone()
                if row:
                    for key, _ in index.vectors.channels[0].neighbors(row[0], 20):
                        yield db.execute("select parent from docs where id=?", (key,)).fetchone()[0]

            popular = (
                r[0]
                for r in db.execute("select parent from docs order by votes desc,rating desc,id")
            )
            if index.segment and mode == "segment":
                from aislerank.recommendation.segments import recommend as learned

                model, counts = index.segment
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
        return [index[i] for i in keys]
    seen = set(recent)
    scores = Counter()
    with index.connect() as db:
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
    return [index[i] for i in choices]
