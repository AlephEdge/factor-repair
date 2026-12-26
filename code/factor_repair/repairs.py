"""High-score caps and folds, and shrinkage of shared factor components."""

import numpy as np

from .execution import Account

TAUS = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])


def peer_geometry(scores, names):
    # Give each trading day equal mass, using at most 16,384 eligible observations.
    quota, remainder = divmod(16384, len(scores))
    samples, weights = [], []
    sample_all = sum(map(len, scores)) <= 16384
    for i, values in enumerate(scores):
        n = len(values) if sample_all else min(len(values), quota + (i < remainder))
        if n:
            samples.append(values[np.linspace(0, len(values) - 1, n, dtype=int)])
            weights.extend([1 / n] * n)
    x = np.concatenate(samples)
    weights = np.asarray(weights) / np.sum(weights)
    mean = weights @ x
    centered = x - mean
    scale = np.maximum(np.sqrt(weights @ (centered**2)), 1e-12)
    z = centered / scale
    cov = z.T @ (weights[:, None] * z)
    cross = z.T @ (weights[:, None] * centered)
    decoders = np.zeros((3, len(names), len(names)))
    for j in range(len(names)):
        peers = [
            p
            for p in range(len(names))
            if p != j and min(scale[p], scale[j]) > 1e-12 and abs(cov[p, j]) < 1 - 1e-10
        ]
        peers.sort(key=lambda p: (-abs(cov[p, j]), names[p]))
        peers = peers[:3]
        if peers:
            beta = np.linalg.solve(
                cov[np.ix_(peers, peers)] + 0.01 * np.eye(len(peers)), cross[peers, j]
            )
            for k, p in enumerate(peers):
                decoders[k, p, j] = -0.5 * beta[k]
    return mean, scale, decoders


def peer_parts(a, geometry):
    mean, scale, decoders = geometry
    return ((a - mean) / scale) @ decoders


def candidates(a, geometry):
    values = [a]
    for slope in (1, 2):
        values.extend(a - slope * np.maximum(a - tau, 0) for tau in TAUS[1:])
    parts = peer_parts(a, geometry)
    for code in range(1, 8):
        active = [p for p in range(3) if code & (1 << p)]
        values.append(a + parts[active].sum(axis=0))
    return values


def select_thresholds(returns):
    """Two coordinate passes over six thresholds × dates × factors.

    Each replacement must preserve its own historical net wealth and strictly
    improve the combined daily portfolio. Candidate zero is the identity.
    """
    wealth = np.log1p(returns).sum(axis=1)
    permitted = wealth >= wealth[0] - 1e-12
    n = returns.shape[2]
    choices = np.zeros(n, dtype=int)
    portfolio = returns[0].mean(axis=1)
    score = np.log1p(portfolio).sum()
    for _ in range(2):
        changed = False
        for j in range(n):
            proposed = (
                portfolio[None, :] + (returns[:, :, j] - returns[choices[j], :, j]) / n
            )
            scores = np.log1p(proposed).sum(axis=1)
            scores[~permitted[:, j]] = -np.inf
            best = int(np.argmax(scores))
            if scores[best] > score + 1e-12:
                choices[j] = best
                portfolio = proposed[best]
                score = scores[best]
                changed = True
        if not changed:
            break
    return TAUS[choices]


def select_quarterly_repairs(days, geometry, names, settings, assets):
    """Replay original, five caps, five folds and seven peer subsets from cash."""
    if not days:
        raise ValueError("Threshold selection requires settled historical returns")
    account = Account(18 * len(names), assets, settings)
    history = []
    for _, ids, a, fields in days:
        scores = np.concatenate([x.T for x in candidates(a, geometry)])
        net = account.step(scores, ids, fields)
        history.append(net.reshape(18, len(names)))
    returns = np.stack(history, axis=1)
    cap = select_thresholds(returns[[0, *range(1, 6)]])
    fold = select_thresholds(returns[[0, *range(6, 11)]])
    wealth = np.log1p(returns[[0, *range(11, 18)]]).sum(axis=1)
    masks = np.zeros(len(names), dtype=int)
    for j in range(len(names)):
        if wealth[:, j].max() > wealth[0, j] + 1e-12:
            ties = np.flatnonzero(wealth[:, j] >= wealth[:, j].max() - 1e-12)
            masks[j] = min(ties, key=lambda code: (int(code).bit_count(), code))
    return cap, fold, masks
