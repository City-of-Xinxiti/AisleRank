"""Seeded policy, experiment and auction simulations."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import chisquare, norm
from sklearn.linear_model import LogisticRegression


def run(seed=42, n=20000):
    rng = np.random.default_rng(seed)
    rewards = np.array([0.01, 0.04, 0.06, 0.12])
    results = {"seed": seed, "rounds": n}
    for policy in ["random", "ucb", "thompson"]:
        count = np.zeros(4)
        clicks = np.zeros(4)
        for t in range(n):
            if policy == "ucb":
                action = np.argmax(clicks / (count + 1) + np.sqrt(2 * np.log(t + 2) / (count + 1)))
            elif policy == "thompson":
                action = np.argmax(rng.beta(1 + clicks, 1 + count - clicks))
            else:
                action = rng.integers(4)
            count[action] += 1
            clicks[action] += rng.random() < rewards[action]
        results[policy] = dict(
            allocations=count.tolist(),
            reward=clicks.sum() / n,
            expected_regret=float(count @ (rewards.max() - rewards)),
        )
    prop = np.array([0.65, 0.2, 0.1, 0.05])
    action = rng.choice(4, n, p=prop)
    y = rng.random(n) < rewards[action]
    weights = (action == 3) / prop[action]
    baseline = LogisticRegression().fit(np.eye(4)[action[: n // 2]], y[: n // 2])
    mu = baseline.predict_proba(np.eye(4))[:, 1]
    dr = mu[3] + weights * (y - mu[action])
    results["off_policy"] = dict(
        truth=rewards[3],
        ips=np.mean(weights * y),
        snips=weights @ y / weights.sum(),
        dr=dr[n // 2 :].mean(),
        naive=y.mean(),
    )
    pre = rng.normal(size=n)
    treatment = rng.integers(2, size=n)
    outcome = 0.5 * pre + 0.03 * treatment + rng.normal(size=n)
    adjusted = outcome - np.cov(outcome, pre)[0, 1] / np.var(pre, ddof=1) * (pre - pre.mean())
    results["srm_p"] = float(chisquare(np.bincount(treatment)).pvalue)
    for name, values in [("raw", outcome), ("cuped", adjusted)]:
        a, b = [values[treatment == i] for i in range(2)]
        delta = b.mean() - a.mean()
        se = np.sqrt(np.var(a) / len(a) + np.var(b) / len(b))
        results[name] = dict(
            effect=delta,
            ci95=[delta - 1.96 * se, delta + 1.96 * se],
            mde80=(norm.ppf(0.975) + norm.ppf(0.8)) * se,
        )
    budget = 300.0
    spend = 0.0
    wins = 0
    for t, prices in enumerate(rng.uniform(0.1, 1, (n, 3)), 1):
        bid = 0.8 if spend < budget * t / n else 0
        clearing = prices.max()
        if bid > clearing and spend + clearing <= budget:
            spend += clearing
            wins += 1
    results["second_price"] = dict(budget=budget, spend=spend, wins=wins)
    return results


if __name__ == "__main__":
    Path("data/processed/policy.json").write_text(json.dumps(run(), indent=2))
