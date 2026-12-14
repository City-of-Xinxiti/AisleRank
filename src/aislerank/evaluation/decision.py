"""Synthetic long-horizon policies and randomized treatment evaluation."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from aislerank.evaluation.snapshot import OUT


def policy(seed, gamma):
    rng = np.random.default_rng(seed)
    q = np.zeros((4, 2))
    rewards = []
    for episode in range(1000):
        state, total = 2, 0
        for step in range(20):
            action = (
                int(rng.integers(2))
                if episode < 900 and rng.random() < 0.1
                else int(q[state].argmax())
            )
            reward = int(rng.random() < 0.15 + 0.15 * state + 0.18 * action)
            next_state = int(np.clip(state + 1 - 2 * action, 0, 3))
            future = q[next_state].max() if step < 19 else 0
            if episode < 900:
                q[state, action] += 0.1 * (reward + gamma * future - q[state, action])
            state = next_state
            total += reward
        if episode >= 900:
            rewards.append(total)
    return np.mean(rewards)


def run():
    rng = np.random.default_rng(42)
    n = 40000
    features = rng.normal(size=(n, 4))
    treatment = rng.integers(2, size=n)
    logits = -1 + features[:, 0] + treatment * (0.8 * features[:, 1] - 0.2)
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(float)
    valid = np.arange(n) >= n // 2
    estimates = []
    for group in range(2):
        train = (~valid) & (treatment == group)
        estimates.append(
            LogisticRegression().fit(features[train], y[train]).predict_proba(features[valid])[:, 1]
        )
    result = {"simulation": True}
    for name, score in [
        ("random", rng.random(n // 2)),
        ("conversion", estimates[1]),
        ("uplift", estimates[1] - estimates[0]),
    ]:
        # Inverse propensity with randomization probability 0.5.
        values = (2 * y[valid] * (2 * treatment[valid] - 1))[np.argsort(-score)]
        curve = np.cumsum(values) / len(values)
        auuc = curve.mean()
        top = values[: len(values) // 5]
        half = 1.96 * top.std() / np.sqrt(len(top))
        result[name] = dict(
            auuc=auuc,
            qini=auuc - curve[-1] / 2,
            top20_lift=top.mean(),
            ci95=[top.mean() - half, top.mean() + half],
        )
    for name, gamma in [("myopic", 0), ("q_learning", 0.9)]:
        samples = [policy(seed, gamma) for seed in range(3)]
        result[name] = dict(reward=np.mean(samples), std=np.std(samples))
    touches = rng.integers(0, 4, (int(y.sum()), 3))
    result["attribution"] = dict(
        conversions=int(y.sum()),
        last=np.bincount(touches[:, -1]).tolist(),
        fractional=(np.bincount(touches.ravel()) / 3).tolist(),
    )
    print(result)
    (OUT / "decision.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
