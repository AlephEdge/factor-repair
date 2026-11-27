#!/usr/bin/env python3
"""B_factor step 2: each factor picks its own condition every quarter (three pre-registered rules).

g(f,c,q) is factor f's shadow gain over A under condition c in quarter q (shadow.py).
At the start of quarter Q, using completed quarters only:
- B    : B itself; every factor takes the market-level two-quarter choice (S, candidate_history).
- B_f  : score(f,c) = s(f,c), the factor's own mean gain over the last two completed quarters.
- B_fs : score(f,c) = S(c) + beta * (s(f,c) - mean over factors of s(., c)).
- B_fl : score(f,c) = S(c) + beta_L * (L(f,c) - mean over factors of L(., c)), where L is the
         factor's mean gain over all completed quarters since 2019Q1.
The best condition with a positive score is chosen, else A; fewer than two quarters gives A.
beta and beta_L are pooled slopes through the origin of the next quarter's factor deviation on
the evidence deviation, over every market, factor, condition and outcome quarter completed
before Q, clipped to [0, 1]: 0 is B itself, 1 trusts each factor's own evidence fully.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'runs' / 'b_factor'
CANDIDATES = ['liquidity_high_soft', 'liquidity_low_soft', 'volatility_high_soft', 'volatility_low_soft']
TAGS = ['B_f', 'B_fs', 'B_fl']
MARKETS = ['sp500', 'nasdaq100', 'csi300', 'star50', 'sse50', 'csi1000']


def market_gains(history):
    """B's own quarterly evidence: each condition's 41-sleeve shadow return minus A's."""
    table = history.pivot(index='quarter', columns='candidate', values='return').sort_index()
    return table[CANDIDATES].sub(table.original, axis=0)


def factor_gains(quarterly):
    """(quarter, factor) x condition: each factor sleeve's quarterly return minus its A sleeve's."""
    table = quarterly.pivot_table(index=['quarter', 'factor'], columns='candidate', values='return').sort_index()
    return table[CANDIDATES].sub(table.original, axis=0)


def quarters(gains):
    return sorted(gains.index.get_level_values(0).unique())


def evidence(gains, quarter, window=2):
    """Factor x condition mean gain over the last `window` completed quarters (None: all of them).
    Needs at least two completed quarters, else None."""
    done = [q for q in quarters(gains) if q < quarter]
    used = done[-window:] if window else done
    if len(used) < 2:
        return None
    return gains.loc[used].groupby(level='factor').mean()


def deviation(table):
    """Each factor's departure from the cross-factor mean, per condition."""
    return table - table.mean(axis=0)


def pair_sums(gains_by_market, window):
    """Per market and outcome quarter q: sums for regressing q's factor deviation on the
    deviation of the evidence available at q's start."""
    rows = []
    for market, gains in gains_by_market.items():
        for q in quarters(gains):
            x = evidence(gains, q, window)
            if x is None:
                continue
            dx, dy = deviation(x), deviation(gains.loc[q].loc[x.index])
            rows.append({'market': market, 'quarter': q, 'sxy': float((dx * dy).to_numpy().sum()),
                         'sxx': float((dx ** 2).to_numpy().sum()), 'n': dx.size})
    return pd.DataFrame(rows, columns=['market', 'quarter', 'sxy', 'sxx', 'n'])


def slope(sums, quarter):
    """Pooled slope through the origin from outcome quarters completed before `quarter`, in [0, 1]."""
    past = sums[sums.quarter < quarter]
    if not len(past) or past.sxx.sum() <= 0:
        return 0.0, 0
    return float(np.clip(past.sxy.sum() / past.sxx.sum(), 0.0, 1.0)), int(past.n.sum())


def pick(scores):
    """Per row (factor) of a factor x condition table: the best positive condition, else 'original'.
    Ties go to the first condition in B's order, as pandas idxmax does in B's own rule."""
    values = scores[CANDIDATES].to_numpy()
    best = values.argmax(axis=1)
    return np.where(values.max(axis=1) > 0, np.array(CANDIDATES)[best], 'original')


def decide(market_gains_by_market, gains_by_market, starts):
    """Choices of B, B_f, B_fs and B_fl for every market, decision quarter and factor, and the
    slopes used. Decision quarters run from each market's start quarter to its last quarter."""
    sums2, sums_l = pair_sums(gains_by_market, 2), pair_sums(gains_by_market, None)
    rows, slopes = [], {}
    for market, gains in gains_by_market.items():
        mg = market_gains_by_market[market]
        for quarter in [q for q in quarters(gains) if q >= starts[market]]:
            if quarter not in slopes:
                slopes[quarter] = (*slope(sums2, quarter), *slope(sums_l, quarter))
            beta, _, beta_l, _ = slopes[quarter]
            factors = sorted(gains.loc[quarter].index)
            done = [q for q in mg.index if q < quarter][-2:]
            s, long_run = evidence(gains, quarter, 2), evidence(gains, quarter, None)
            if len(done) < 2 or s is None:
                choice = {tag: np.full(len(factors), 'original') for tag in ['B', *TAGS]}
            else:
                market_score = mg.loc[done].mean()
                same = pd.DataFrame([market_score] * len(factors), index=factors)
                choice = {'B': pick(same), 'B_f': pick(s.loc[factors]),
                          'B_fs': pick(market_score + beta * deviation(s).loc[factors]),
                          'B_fl': pick(market_score + beta_l * deviation(long_run).loc[factors])}
            rows.append(pd.DataFrame({'market': market, 'quarter': quarter, 'factor': factors, **choice}))
    beta = pd.DataFrame([{'quarter': q, 'beta': v[0], 'pairs': v[1], 'beta_L': v[2], 'pairs_L': v[3]}
                         for q, v in sorted(slopes.items())])
    return pd.concat(rows, ignore_index=True), beta


def load(plan):
    gains, mgains, starts = {}, {}, {}
    for market in MARKETS:
        gains[market] = factor_gains(pd.read_csv(OUT / 'shadow' / f'{market}_quarterly.csv'))
        mgains[market] = market_gains(pd.read_csv(ROOT / f'runs/unified_six_markets/{market}/candidate_history.csv'))
        starts[market] = str(pd.Period(plan['markets'][market]['start'], freq='Q'))
    return gains, mgains, starts


def check_b(choices):
    """B's column must be exactly the original study's market-level choice."""
    for market, part in choices.groupby('market'):
        ops = pd.read_csv(ROOT / f'runs/unified_six_markets/{market}/base_operations.csv').set_index('quarter').candidate
        mine = part.groupby('quarter').B.agg(lambda c: c.unique()[0] if c.nunique() == 1 else 'MIXED')
        if sorted(mine.index) != sorted(ops.index) or list(mine) != list(ops.loc[mine.index]):
            raise AssertionError(f'{market}: B reproduced from candidate_history differs from base_operations.csv')


def shadow_gain(choices, gains_by_market, tag):
    """Per market-quarter: mean over factors of the shadow gain of each factor's choice (A = 0)."""
    out = []
    for (market, quarter), part in choices.groupby(['market', 'quarter']):
        g = gains_by_market[market].loc[quarter].assign(original=0.0)
        out.append({'market': market, 'quarter': quarter,
                    'gain': float(np.mean([g.loc[f, c] for f, c in zip(part.factor, part[tag])]))})
    return pd.DataFrame(out).set_index(['market', 'quarter']).gain


def diagnostics(choices, beta, gains_by_market):
    t = lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    partial = lambda idx: [q == '2026Q2' or (m == 'star50' and q == '2020Q3') for m, q in idx]
    gains = {tag: shadow_gain(choices, gains_by_market, tag) for tag in ['B', *TAGS]}
    keep = ~np.array(partial(gains['B'].index))
    rows = []
    for tag in TAGS:
        x, b = gains[tag][keep], gains['B'][keep]
        differs = (choices[tag] != choices.B)
        rows.append({'tag': tag, 'quarters': int(keep.sum()), 'shadow_vs_A_pp': x.mean() * 100, 't_vs_A': t(x),
                     'shadow_vs_B_pp': (x - b).mean() * 100, 't_vs_B': t(x - b),
                     'markets_positive_vs_B': int(((x - b).groupby(level=0).mean() > 0).sum()),
                     'share_factor_quarters_not_B': float(differs.mean()),
                     'share_on_top_option': float(choices.groupby(['market', 'quarter'])[tag].agg(
                         lambda c: c.value_counts(normalize=True).iloc[0]).mean())})
    b = gains['B'][keep]
    rows.append({'tag': 'B', 'quarters': int(keep.sum()), 'shadow_vs_A_pp': b.mean() * 100, 't_vs_A': t(b),
                 'share_factor_quarters_not_B': 0.0, 'share_on_top_option': 1.0})
    persistence = []
    for window, name in [(2, 'two_quarter'), (None, 'long_run')]:
        for market, g in [('ALL', None), *gains_by_market.items()]:
            xs, ys = [], []
            for m, gm in (gains_by_market.items() if g is None else [(market, g)]):
                for q in quarters(gm):
                    x = evidence(gm, q, window)
                    if x is not None:
                        xs.append(deviation(x).to_numpy().ravel())
                        ys.append(deviation(gm.loc[q].loc[x.index]).to_numpy().ravel())
            persistence.append({'evidence': name, 'market': market,
                                'corr_next_quarter_factor_deviation': float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])})
    return pd.DataFrame(rows), pd.DataFrame(persistence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    args = p.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    gains, mgains, starts = load(plan)
    choices, beta = decide(mgains, gains, starts)
    check_b(choices)
    choices.to_csv(OUT / 'choices.csv', index=False)
    beta.to_csv(OUT / 'beta.csv', index=False)
    summary, persistence = diagnostics(choices, beta, gains)
    results = HERE / 'results'
    results.mkdir(exist_ok=True)
    summary.to_csv(results / 'shadow_summary.csv', index=False)
    persistence.to_csv(results / 'persistence.csv', index=False)
    beta.to_csv(results / 'beta.csv', index=False)
    pd.set_option('display.width', 220)
    print('B reproduced from candidate_history: identical to base_operations.csv')
    print(beta.round(3).to_string(index=False))
    print(persistence.round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
