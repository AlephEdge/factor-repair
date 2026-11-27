"""v5_long's six-dimension momentum rule (no machine learning).

For each style dimension k (liq5, liq20, liq60, vol5, vol20, vol60):
    w_k = clip(m_k / q_k, -1, 1)
m_k is the dimension's mean daily style spread (high-minus-low shadow account) over the last 126
known days, i.e. base_k of the feature table (through day t-2); q_k is the 90th percentile of
|m_k| over the market's own past (expanding, at least HISTORY days). Same definition as
v6_ffn's M6. hold_quarterly keeps each quarter's first-day weights for the whole quarter;
keep_only zeroes every dimension but the named ones (M2_q: B's own liq20 and vol20).
"""
from __future__ import annotations

import numpy as np

DIMS = ['liq5', 'liq20', 'liq60', 'vol5', 'vol20', 'vol60']
QUANTILE, HISTORY = 0.9, 250


def momentum_weights(table):
    """Daily weights for every row; each market's rows must be in date order."""
    W = np.zeros((len(table), len(DIMS)))
    base = table[[f'base_{k}' for k in DIMS]]
    for _, idx in table.groupby('market').indices.items():
        m = base.iloc[idx]
        q = m.abs().expanding(HISTORY).quantile(QUANTILE)
        W[idx] = np.nan_to_num((m / q.where(q > 0)).clip(-1, 1).to_numpy())
    return W


def keep_only(weights, dims):
    """The same weights with every dimension outside `dims` set to 0."""
    out = np.zeros_like(weights)
    for k in dims:
        out[:, DIMS.index(k)] = weights[:, DIMS.index(k)]
    return out


def hold_quarterly(table, weights):
    """Each market's weights fixed at their value on the quarter's first trading day."""
    out = np.zeros_like(weights)
    quarters = table.date.dt.to_period('Q')
    for _, idx in table.groupby(['market', quarters]).indices.items():
        out[idx] = weights[idx.min()]
    return out
