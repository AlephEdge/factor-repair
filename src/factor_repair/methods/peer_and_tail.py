"""High-score caps and folds, and shrinkage of shared factor components."""

import numpy as np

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
