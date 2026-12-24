"""Single-slot auctions. Budgets and billing use simulated points."""

from decimal import ROUND_CEILING, Decimal

from sqlalchemy import text


def estimates(db, ids):
    rows = db.execute(
        text("""select ad_id,count(seen),count(clicked),
        count(*) filter(where clicked is not null and exists(select from attributed_orders o where o.request=d.request
        and o.position=d.position and o.paid between clicked and clicked+interval '24 hours'))
        from ad_delivery d where ad_id=any(:ids) and created between now()-interval '30 days' and now()-interval '24 hours'
        group by ad_id"""),
        dict(ids=ids),
    )
    return {a: ((c + 1) / (n + 20), (y + 1) / (c + 10)) for a, n, c, y in rows}


def clear(offers, forecasts, pricing, reserve):
    ranked = []
    for remaining, ad in offers:
        ctr, cvr = forecasts.get(ad.ad_id, (0.05, 0.1))
        billing = ad.target.get("billing", "cpc")
        if pricing == "legacy" and billing != "cpc":
            continue
        if pricing == "legacy":
            value = min(ad.bid, int(remaining))
        else:
            factor = Decimal(str(ctr)) * 1000
            if billing == "ocpm":
                factor *= Decimal(str(cvr))
            cap = Decimal(remaining) * (1000 if billing == "ocpm" else factor)
            value = min(Decimal(ad.bid) * factor, cap)
        if value >= (1 if pricing == "legacy" else reserve):
            ranked.append((value, ad, ctr, cvr, billing))
    if not ranked:
        return None
    ranked.sort(key=lambda row: (-row[0], row[1].id))
    top, ad, ctr, cvr, billing = ranked[0]
    other = next((v for v, a, *_ in ranked[1:] if a.owner != ad.owner), 0)
    if pricing == "legacy":
        price = min(top, other + 1)
    else:
        # For one slot VCG is the displaced competitor's welfare.
        threshold = min(
            top,
            max(
                Decimal(reserve),
                Decimal(other) + (Decimal("0.001") if pricing == "gsp" and other else 0),
            ),
        )
        scale = Decimal(1000) if billing == "ocpm" else Decimal(str(ctr)) * 1000
        price = (threshold / scale).quantize(Decimal(".001"), rounding=ROUND_CEILING)
    return (
        ad,
        price,
        billing,
        dict(pctr=ctr, pcvr=cvr, value=float(top), runner_up=float(other), reserve=reserve),
    )


def attribution(db, start, end):
    return [
        dict(r)
        for r in db.execute(
            text("""
    with touches as (
      select o.order_id,o.cents,d.campaign,d.request,d.clicked,
        row_number() over(partition by o.order_id order by d.clicked desc,d.request) as rn,
        count(*) over(partition by o.order_id) n
      from attributed_orders o left join rank_lists l on l.id=o.request
      left join lateral (select visitor,item from rank_activity where request=o.request and position=o.position
          and kind='click' and to_timestamp(received) between o.paid-interval '24 hours' and o.paid limit 1) bought on true
      join ad_delivery d on d.visitor=coalesce(bought.visitor,l.visitor) and d.clicked between o.paid-interval '24 hours' and o.paid
      left join rank_lists a on a.id=d.request
      where coalesce(bought.item,l.cards->(o.position-1)->>0)=coalesce(a.cards->(d.position-1)->>0,
        (select item from rank_activity where request=d.request and position=d.position and kind='click' limit 1))
        and o.position>=1
    ), spend as (
      select campaign,sum(price) filter(where charged is not null) points,count(seen) views,count(clicked) clicks,
      avg((forecasts->>'pctr')::float) pctr,avg((forecasts->>'pcvr')::float) pcvr
      from ad_delivery where created>=coalesce(cast(:start as date)::timestamp at time zone 'UTC',now()-interval '30 days')
        and created<coalesce((cast(:end as date)+1)::timestamp at time zone 'UTC',now()) group by campaign
    ), credit as (
      select t.campaign,sum(cents) filter(where rn=1) last_cents,
          sum(cents::numeric/n) multi_cents,sum(1.0/n) conversions
      from touches t join ad_delivery d using(request)
      where d.created>=coalesce(cast(:start as date)::timestamp at time zone 'UTC',now()-interval '30 days')
        and d.created<coalesce((cast(:end as date)+1)::timestamp at time zone 'UTC',now()) group by t.campaign
    )
    select s.*,coalesce(last_cents,0) last_cents,round(coalesce(multi_cents,0),2) multi_cents,
       round(points/nullif(conversions,0),3) cpa,round((coalesce(multi_cents,0)-points)/nullif(points,0),4) simulated_roi
    from spend s left join credit using(campaign) order by campaign"""),
            dict(start=start, end=end),
        ).mappings()
    ]


def interval(treated, conversions, controls, baseline):
    from math import hypot, sqrt

    def wilson(n, k):
        z = 1.95996398454
        p = k / n
        mid = (k + z * z / 2) / (n + z * z)
        radius = z * sqrt(n * p * (1 - p) + z * z / 4) / (n + z * z)
        return p, mid - radius, mid + radius

    if not treated or not controls:
        return None, None
    p, lo, hi = wilson(treated, conversions)
    q, left, right = wilson(controls, baseline)
    return max(-1, p - q - hypot(p - lo, right - q)), min(1, p - q + hypot(hi - p, q - left))


def lift(db, start, end):
    rows = [
        dict(r)
        for r in db.execute(
            text("""
    with cohort as (
       select experiment,visitor,control,min(created) entered from ad_trials where visitor is not null
       group by experiment,visitor,control
    ), results as (
       select experiment,control,visitor,exists(select from attributed_orders o left join commerce_metrics m on o.request=m.id left join rank_lists l on o.request=l.id
       where coalesce(m.actor,l.visitor)=c.visitor and o.paid between entered and entered+interval '24 hours' and coalesce(m.created,l.created)>=entered) converted
       from cohort c where entered<=now()-interval '24 hours'
       and entered>=coalesce(cast(:start as date)::timestamp at time zone 'UTC',now()-interval '30 days')
       and entered<coalesce((cast(:end as date)+1)::timestamp at time zone 'UTC',now())
    )
    select experiment,count(*) filter(where control) controls,count(*) filter(where not control) treated,
      count(*) filter(where control and converted) control_orders,count(*) filter(where not control and converted) treated_orders,
      avg(converted::int) filter(where not control)-avg(converted::int) filter(where control) incremental_cvr
    from results group by experiment"""),
            dict(start=start, end=end),
        ).mappings()
    ]

    for r in rows:
        r["ci_low"], r["ci_high"] = interval(
            r["treated"], r["treated_orders"], r["controls"], r["control_orders"]
        )
    return rows
