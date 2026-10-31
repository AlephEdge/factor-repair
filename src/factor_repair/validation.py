"""Performance and paired permutation tests, independent of the repair method.

A is an array of factor scores (factors × panel rows). ``method(A)`` returns
the final scores B with fitted choices held fixed. The same permuted A is
evaluated both alone and through that method. Validation never selects rules.
"""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd

from .execution import average_long_only_portfolios


def _scores(values, rows):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != rows:
        raise ValueError("Scores must have shape (factors, panel rows)")
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite")
    return values


def permute(frame, a, groups=None, *, seed=0, fixed=None):
    """Permute each factor within date and optional predeclared groups.

    Ineligible stocks and explicitly fixed boundary rows stay unchanged.
    Group definitions are supplied by the study, not inferred from its results.
    """
    a = _scores(a, len(frame))
    result = a.copy()
    groups = np.zeros(len(frame), dtype=int) if groups is None else np.asarray(groups)
    if groups.ndim != 1 or len(groups) != len(frame) or pd.isna(groups).any():
        raise ValueError("One nonmissing group label is required per panel row")
    fixed = np.zeros(len(frame), dtype=bool) if fixed is None else np.asarray(fixed, bool)
    if fixed.shape != (len(frame),):
        raise ValueError("One fixed-row indicator is required per panel row")
    eligible = frame.eligible.to_numpy(bool) & ~fixed
    for date, positions in frame.groupby('date', sort=True).indices.items():
        entropy = hashlib.sha256(f'{seed}|{date}'.encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(entropy, 'little'))
        for group in sorted(pd.unique(groups)):
            ix = np.asarray(positions)
            ix = ix[eligible[ix] & (groups[ix] == group)]
            for factor in range(len(a)):
                result[factor, ix] = a[factor, rng.permutation(ix)]
    return result


def performance(daily, periods=252):
    """Cumulative and annual net returns, risk, turnover and paid costs."""
    rows = []
    for policy, part in daily.groupby('policy', sort=False):
        part = part.sort_values('date')
        r = part.net_return.to_numpy(float)
        wealth = np.cumprod(1 + r)
        if not len(r) or not np.isfinite(r).all() or (r <= -1).any():
            raise ValueError("Daily returns must be finite and greater than -1")
        volatility = float(np.std(r, ddof=1)) if len(r) > 1 else 0.
        peaks = np.maximum.accumulate(np.r_[1., wealth])[1:]
        rows.append(dict(policy=policy, trading_days=len(r),
            cumulative_return=wealth[-1]-1,
            annual_return=wealth[-1]**(periods/len(r))-1,
            annual_volatility=volatility*np.sqrt(periods),
            sharpe=float(np.mean(r)/volatility*np.sqrt(periods)) if volatility else 0.,
            max_drawdown=float(np.min(wealth/peaks-1)),
            annual_mean_cost=float(part.cost.mean()*periods),
            mean_turnover=float(part.turnover.mean())))
    return pd.DataFrame(rows)


def compare(daily, periods=252):
    """Paired effects in percentage points; arithmetic annualization, not CAGR."""
    required = {'A', 'B', 'permuted_A', 'permuted_B'}
    net = daily.pivot(index='date', columns='policy', values='net_return').sort_index()
    if not required.issubset(net.columns) or net[list(required)].isna().any().any():
        raise ValueError("Validation requires four accounts on the same dates")
    gross = daily.pivot(index='date', columns='policy', values='gross_return').reindex(net.index)
    if gross[list(required)].isna().any().any():
        raise ValueError("Gross returns must use the same paired dates")
    scale = periods*100
    gain = net.B-net.A
    permuted_gain = net.permuted_B-net.permuted_A
    return dict(real_gain_pp=float(gain.mean()*scale),
        permuted_gain_pp=float(permuted_gain.mean()*scale),
        repair_dependence_pp=float((gain-permuted_gain).mean()*scale),
        B_information_pp=float((net.B-net.permuted_B).mean()*scale),
        gross_repair_dependence_pp=float(((gross.B-gross.A)-
            (gross.permuted_B-gross.permuted_A)).mean()*scale))


def validate(frame, a, method, cfg, *, groups=None, seed=0, fixed=None):
    """Evaluate A and method(A), then their paired permutation counterparts.

    ``method`` receives the full aligned panel of scores, including for methods
    using temporal operations. It must recompute B from its argument without
    refitting selection rules. Quarter chunks only bound execution memory;
    holdings and cash carry across every chunk, with no quarterly reset.
    """
    if cfg.execution != 'long_only':
        raise ValueError("This validation uses the study's long-only execution")
    if not frame.date.is_monotonic_increasing or frame.duplicated(['date', 'asset']).any():
        raise ValueError("Panel rows must be date-sorted with unique date/asset pairs")
    a = _scores(a, len(frame))
    pa = permute(frame, a, groups, seed=seed, fixed=fixed)
    signals = {'A': a, 'B': _scores(method(a.copy()), len(frame)),
               'permuted_A': pa, 'permuted_B': _scores(method(pa.copy()), len(frame))}
    rows = []
    quarters = frame.date.dt.to_period('Q')
    for policy, scores in signals.items():
        state = None
        for quarter in sorted(quarters.unique()):
            mask = (quarters == quarter).to_numpy()
            account = average_long_only_portfolios(
                frame.loc[mask].reset_index(drop=True), scores[:, mask], cfg,
                initial_states=state, return_terminal_states=True)
            state = account.attrs['terminal_states']
            account.attrs = {}
            account = account.reset_index()
            account['gross_return'] = account.net_return + account.cost
            account['policy'] = policy
            rows.append(account)
    daily = pd.concat(rows, ignore_index=True)
    return daily, performance(daily, cfg.periods_per_year), compare(daily, cfg.periods_per_year)
