"""Train deployable recommendation heads from logged impressions or seeded fixtures."""

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from aislerank.data.catalog import load_catalog
from aislerank.recommendation.policy import fields, identity, predict


def fixture(products, n=12000):
    rng = np.random.default_rng(42)
    value_rng = np.random.default_rng(24)
    for i in range(n):
        p = products[int(rng.integers(len(products)))]
        a, f = rng.random(2)
        prop = 1 / np.sqrt(rng.integers(1, 11))
        if rng.random() > prop:
            continue
        click = rng.random() < 0.03 + 0.2 * a + 0.16 * f + 0.05 * (p.average_rating or 0)
        sale = click and rng.random() < 0.05 + 0.3 * f
        yield (
            str(i % 1200),
            fields(p, a, f),
            int(click),
            int(sale),
            prop,
            (value_rng.exponential(10 + 45 * f) if click else None),
            ((p.price or 12) * 100 if sale else 0),
        )


def logged(db, catalog, products):
    from sqlalchemy import text

    by_key = {(p.product_id, p.source.dataset, p.source.record_id): p for p in products}
    rows = db.execute(
        text("""
    with impressions as (
      select visitor,item,source,line,position,request,min(received) as shown
      from rank_activity where catalog=:cat and origin='live' and ad_id is null and kind='impression'
      group by visitor,item,source,line,position,request
      having min(received)<extract(epoch from now())-90000
    )
    select i.*,a.clicked,(select sum(cents) from attributed_orders o where o.request=i.request and o.position=i.position
        and o.paid between to_timestamp(a.clicked) and to_timestamp(a.clicked)+interval '24 hours') paid,
    (select least(sum(dwell_ms),1800000)/1000.0 from rank_activity where request=i.request and item=i.item and visitor=i.visitor
    and position=i.position and origin='live' and kind='view' and dwell_ms is not null and received between a.clicked and a.clicked+1800) dwell
    from impressions i left join lateral (
       select min(received) clicked from rank_activity where visitor=i.visitor and request=i.request and position=i.position
       and item=i.item and origin='live' and kind='click' and received between i.shown and i.shown+600
    ) a on true order by i.visitor,i.shown,i.request,i.position"""),
        dict(cat=catalog),
    )
    from heapq import heappop, heappush

    prev = None
    for u, item, source, line, pos, _req, ts, clicked, paid, dwell in rows:
        if u != prev:
            stats = defaultdict(int)
            views = 0
            pending = []
            prev = u
        while pending and pending[0][0] < ts:
            _, category = heappop(pending)
            stats[category] += 1
        p = by_key.get((item, source, line))
        if not p:
            continue
        n = sum(stats.values())
        yield (
            u,
            fields(p, n / max(1, views), stats[source] / max(1, n)),
            int(clicked is not None),
            int(paid is not None),
            1 / np.sqrt(pos),
            float(dwell) if dwell is not None else None,
            int(paid or 0),
        )
        views += 1
        if clicked is not None:
            heappush(pending, (clicked, source))


def train(rows, folder, catalog, origin):
    import torch

    from aislerank.evaluation.multitask import Multi

    torch.set_num_threads(2)
    users, x, c, y, prop, dwell, cents = zip(*rows, strict=True)
    bucket = np.array(
        [int.from_bytes(hashlib.sha256(u.encode()).digest()[:4], "big") % 10 for u in users]
    )
    test = bucket < 2
    validation = bucket == 2
    x = torch.tensor(x)
    labels = torch.tensor(list(zip(c, y, strict=True)), dtype=torch.float32)
    # Bounded log targets in seconds and USD cents. Missing views are unobserved.
    scale = np.log1p([1800.0, 1_000_000.0])
    raw = np.array([[d or 0, v] for d, v in zip(dwell, cents, strict=True)])
    targets = torch.tensor(np.minimum(1, np.log1p(raw) / scale), dtype=torch.float32)
    mask = torch.tensor([[d is not None, True] for d in dwell])
    weights = torch.tensor(np.clip(1 / np.array(prop), 1, 10), dtype=torch.float32)[:, None]
    if not test.any() or not validation.any() or not (bucket > 2).any():
        raise ValueError("Need separate training and holdout users")
    report = {}
    best = float("inf")
    ids = torch.where(torch.tensor(bucket > 2))[0]
    rng = np.random.default_rng(42)
    baseline = None
    for kind in ("separate", "esmm", "mmoe", "ple"):
        for method in ("plain", "negative_sampling", "ips", "dr"):
            torch.manual_seed(42)
            model = Multi(kind, tasks=4)
            opt = torch.optim.AdamW(model.parameters(), lr=0.006)
            selected = ids
            if method == "negative_sampling":
                selected = ids[(labels[ids, 0] > 0) | torch.tensor(rng.random(len(ids)) < 0.5)]
            for _ in range(4):
                for b in selected[torch.randperm(len(selected))].split(256):
                    opt.zero_grad()
                    out = model(x[b])
                    prob = out[:, :2]
                    loss = torch.nn.functional.binary_cross_entropy(
                        prob, labels[b], reduction="none"
                    )
                    if method == "ips":
                        loss = loss * weights[b] / weights[ids].mean()
                    if method == "dr":
                        imputed = torch.nn.functional.binary_cross_entropy(
                            prob, baseline[b, :2], reduction="none"
                        )
                        loss = imputed + weights[b] * (loss - imputed)
                    extra = (out[:, 2:] - targets[b]).square()
                    if method == "ips":
                        extra = extra * weights[b] / weights[ids].mean()
                    if method == "dr":
                        estimate = (out[:, 2:] - baseline[b, 2:]).square()
                        extra = estimate + weights[b] * (extra - estimate)
                    (loss.mean() + (extra * mask[b]).sum() / mask[b].sum().clamp_min(1)).backward()
                    opt.step()
            with torch.no_grad():
                if baseline is None:
                    baseline = model(x)
                pred = model(x[test]).numpy()
                valid = model(x[validation])
                valid[:, 1] = torch.minimum(valid[:, 0], valid[:, 1])
                value = float(
                    torch.nn.functional.binary_cross_entropy(valid[:, :2], labels[validation])
                )
                regression = float(
                    (valid[:, 2:] - targets[validation]).square()[mask[validation]].mean()
                )
            pred[:, 1] = np.minimum(pred[:, 0], pred[:, 1])
            name = kind + "_" + method
            report[name] = {}
            for i, task in enumerate(("click", "joint")):
                truth = labels[test, i].numpy()
                prob = pred[:, i]
                report[name][task] = dict(
                    auc=float(roc_auc_score(truth, prob)) if len(set(truth)) == 2 else None,
                    logloss=float(log_loss(truth, prob, labels=[0, 1])),
                    calibration=float(abs(prob.mean() - truth.mean())),
                )
            for i, task in enumerate(("dwell_seconds", "order_cents")):
                known = mask[test, i].numpy()
                estimates = np.expm1(pred[:, i + 2] * scale[i])
                report[name][task] = dict(
                    observed=int(known.sum()),
                    mae=float(np.abs(estimates[known] - raw[test, i][known]).mean())
                    if known.any()
                    else None,
                )
            report[name]["validation_mse"] = regression
            report[name]["validation_logloss"] = value
            report[name]["negative_transfer"] = [
                task
                for task in ("click", "joint")
                if report[name][task]["logloss"] > report["separate_plain"][task]["logloss"]
            ]
            if value + regression < best:
                best = value + regression
                state = {k: v.detach().numpy() for k, v in model.state_dict().items()}
                np.testing.assert_allclose(
                    np.stack(predict(dict(kind=kind, weights=state), x[test].numpy()), 1),
                    pred,
                    atol=1e-5,
                )
                chosen = dict(
                    kind=kind,
                    method=method,
                    targets=["click", "joint", "dwell_seconds", "order_cents"],
                    log_scale=scale.tolist(),
                    dwell_observed=int(mask[ids, 0].sum()),
                    catalog=catalog,
                    source=origin,
                    created=int(time.time()),
                    weights={k: v.tolist() for k, v in state.items()},
                )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "joint.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (folder / "model.json").write_text(json.dumps(chosen, allow_nan=False))
    print(len(c), catalog, chosen["kind"], chosen["method"], best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/processed/search_sample"))
    parser.add_argument("--folder", type=Path, default=Path("data/processed/stage5"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--catalog", help="Logged catalog ID for live training")
    args = parser.parse_args()
    products = [p for f in sorted(args.root.glob("meta_*.jsonl")) for p in load_catalog(f)]
    catalog = identity(products)
    if args.live:
        catalog = args.catalog or catalog
        from aislerank.data.shared import connect

        with connect(os.environ["RANK_POSTGRES_DSN"]).connect() as db:
            train(logged(db, catalog, products), args.folder / "live", catalog, "live")
    else:
        train(fixture(products), args.folder, catalog, "synthetic")
