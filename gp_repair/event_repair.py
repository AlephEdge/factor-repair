"""Causal schedules for event-triggered selection of the four fixed repairs.

No candidate construction, GP, fitted predictor, or market-specific parameters.
All outcome inputs must already be aligned to a strictly earlier settlement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CANDIDATES = ('liquidity_high_soft', 'liquidity_low_soft',
              'volatility_high_soft', 'volatility_low_soft')
WARNINGS = ('volatility_jump', 'market_drawdown', 'trend_turn', 'breadth_drop',
            'style_shift', 'factor_ic_decay', 'repair_decay', 'candidate_challenge',
            'any_warning', 'confirmed_warning')
POLICIES = ('quarterly_126', 'monthly_126', *WARNINGS)
SPEC = dict(selection_sessions=126, minimum_settled_sessions=126,
            short_sessions=20, medium_sessions=63, check='first session of each week',
            cooldown_sessions=20, volatility_ratio=1.5, drawdown=-.10,
            breadth_drop=.10, style_correlation_shift=.10,
            challenger_standard_errors=1.0,
            formula='A * (1 + 0.5 * C); or A if no positive historical gain',
            second_layer=False)


def compound(x):
    return float(np.prod(1 + np.asarray(x, float)) - 1)


def choose(history):
    """Same rolling 126 settled observations for every route, including controls."""
    if len(history) < SPEC['minimum_settled_sessions']:
        return 'original', 0.
    recent = history.iloc[-SPEC['selection_sessions']:]
    base = compound(recent.original)
    gains = {p: compound(recent[p])-base for p in CANDIDATES}
    best = max(gains, key=gains.get)
    return (best, gains[best]) if gains[best] > 0 else ('original', 0.)


def flags(history, features, active):
    """Input rows are strictly available before the decision's execution date."""
    result = {k: False for k in WARNINGS}
    if len(history) < 126 or len(features) < 126:
        return result
    r = features.benchmark_return.astype(float)
    short = r.iloc[-20:]
    reference = r.iloc[-126:-20]
    sigma = reference.std(ddof=1)
    result['volatility_jump'] = bool(sigma > 0 and short.std(ddof=1) > 1.5*sigma)
    equity = (1+r.iloc[-63:]).cumprod()
    # Include the starting NAV in the high-water mark.
    peak = max(1., float(equity.max()))
    result['market_drawdown'] = bool(equity.iloc[-1]/peak - 1 < -.10)
    result['trend_turn'] = bool(compound(r.iloc[-20:]) * compound(r.iloc[-63:-20]) < 0)
    result['breadth_drop'] = bool(features.breadth.iloc[-20:].mean() < features.breadth.iloc[-126:-20].mean()-.10)
    result['style_shift'] = bool(abs(features['style'].iloc[-20:].mean()-features['style'].iloc[-126:-20].mean()) > .10)
    result['factor_ic_decay'] = bool(features.mean_ic.iloc[-20:].mean() < 0 and features.mean_ic.iloc[-126:-20].mean() > 0)
    if active != 'original':
        recent_gain = compound(history[active].iloc[-20:])-compound(history.original.iloc[-20:])
        past_gain = compound(history[active].iloc[-126:-20])-compound(history.original.iloc[-126:-20])
        result['repair_decay'] = bool(recent_gain < 0 and past_gain > 0)
    recent = history.iloc[-63:]
    leader = max(CANDIDATES, key=lambda p: compound(recent[p]))
    paired = recent[leader]-recent[active]
    advantage = float(paired.mean())
    se = float(paired.std(ddof=1)/np.sqrt(len(paired)))
    last20 = compound(history[leader].iloc[-20:])-compound(history[active].iloc[-20:])
    result['candidate_challenge'] = bool(leader != active and advantage > se and last20 > 0)
    market = any(result[k] for k in ('volatility_jump','market_drawdown','trend_turn','breadth_drop'))
    structure = result['style_shift']
    efficacy = any(result[k] for k in ('factor_ic_decay','repair_decay','candidate_challenge'))
    result['any_warning'] = bool(market or structure or efficacy)
    result['confirmed_warning'] = sum((market, structure, efficacy)) >= 2
    return result


def schedules(dates, shadows, features, initial='original'):
    """Shadow/features index is label_end, not the date earning that return.

    Strictly exclude settlement on the decision date: signals are chosen before
    that session's opening print. Weekly checks and cooldown prevent chattering.
    """
    dates = pd.DatetimeIndex(dates)
    if not shadows.index.equals(features.index) or not shadows.index.is_monotonic_increasing:
        raise ValueError('settled shadow/features index must match and be sorted')
    active = {p: initial for p in POLICIES}
    last = {p: -10000 for p in POLICIES}
    selections, events = [], []
    previous = None
    for i, date in enumerate(dates):
        n = int(shadows.index.searchsorted(date, side='left'))
        history = shadows.iloc[:n]
        visible = features.iloc[:n]
        ready = len(history) >= SPEC['minimum_settled_sessions']
        weekly = previous is None or date.to_period('W') != previous.to_period('W')
        monthly = previous is None or date.to_period('M') != previous.to_period('M')
        quarterly = previous is None or date.to_period('Q') != previous.to_period('Q')
        # With insufficient history, retain the causally known initial formula.
        for policy in POLICIES:
            reason = ''
            warnings = {}
            if ready:
                if policy == 'quarterly_126' and quarterly:
                    reason = 'calendar_quarter'
                elif policy == 'monthly_126' and monthly:
                    reason = 'calendar_month'
                elif policy in WARNINGS and weekly and i-last[policy] >= SPEC['cooldown_sessions']:
                    warnings = flags(history, visible, active[policy])
                    if warnings[policy]:
                        reason = policy
            if reason:
                candidate, gain = choose(history)
                old = active[policy]
                active[policy] = candidate
                last[policy] = i
                max_end = shadows.index[n-1]
                assert max_end < date
                events.append(dict(date=date, policy=policy, previous=old, candidate=candidate,
                    changed=candidate != old, reason=reason, predicted_gain=gain,
                    evidence_count=min(126,n), max_label_end=max_end,
                    flags='|'.join(k for k,v in warnings.items() if v)))
            selections.append(dict(date=date, policy=policy, candidate=active[policy]))
        previous = date
    return pd.DataFrame(selections), pd.DataFrame(events)
