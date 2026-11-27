#!/usr/bin/env python3
"""Do groups of similar factors prefer the same style condition persistently? (shadow level)

B makes one decision per market and quarter for all 41 factors; b_factor let every factor decide
alone, which lost to B because factor-level preferences do not persist (0.016 vs 0.12 at market
level). Groups sit in between: averaging within a group removes noise if the factors in it share
a stable preference. Fixed before looking at gains:
- Decision unit (granularity ladder): market (1 group, B), family4 (4 a-priori factor families),
  corr4 (4 clusters of the factors' 2019 residual daily A-account returns, averaged over the five
  markets with 2019 data, Ward linkage on sqrt(2 (1 - correlation))), family8 (8 a-priori sub-families),
  per_factor (41 groups, b_factor's B_f).
- Rule: B's own, per group: the condition (high/low liquidity, high/low volatility) with the best
  positive mean gain over A in the last two completed quarters, averaged over the group's
  factors; else A.
- Shadow gain of a market-quarter: mean over factors of the factor's shadow gain under its
  group's choice (b_factor's estimate; the replay of B earns a bit less than its shadow).
- Persistence: correlation of a group's evidence deviation (group mean minus all-factor mean,
  per condition) with its next-quarter deviation, pooled over markets, groups and conditions;
  evidence from the last two completed quarters, and (structural preferences) from all of them.
Per-factor shadow accounts come from runs/b_factor (read-only). Results in results/.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / 'results'
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bf = load_module('b_factor_rules', HERE.parent / 'b_factor' / 'rules.py')
FAMILY8 = {
    'candle': ['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2'],
    'price_level': ['OPEN0', 'HIGH0', 'LOW0'],
    'momentum': ['ROC5', 'MA5', 'RSV5', 'RANK5', 'MAX5', 'MIN5', 'QTLU5', 'QTLD5'],
    'up_down': ['CNTP5', 'CNTN5', 'CNTD5', 'SUMP5', 'SUMN5', 'SUMD5'],
    'volatility': ['STD5', 'BETA5', 'RSQR5', 'RESI5'],
    'extreme_timing': ['IMAX5', 'IMIN5', 'IMXD5'],
    'volume': ['VMA5', 'VSTD5', 'WVMA5', 'VSUMP5', 'VSUMN5', 'VSUMD5'],
    'price_volume_corr': ['CORR5', 'CORD5'],
}
FAMILY4 = {
    'candle_price': FAMILY8['candle'] + FAMILY8['price_level'],
    'momentum_updown': FAMILY8['momentum'] + FAMILY8['up_down'],
    'volatility_timing': FAMILY8['volatility'] + FAMILY8['extreme_timing'],
    'volume_pv': FAMILY8['volume'] + FAMILY8['price_volume_corr'],
}
CLUSTER_YEAR = ('2019-01-01', '2019-12-31')


def as_map(groups):
    return {f: g for g, fs in groups.items() for f in fs}


def residual_corr():
    """Correlation of the factors' residual daily A-account returns in 2019 (each day minus the
    cross-factor mean), averaged over the markets with 2019 data; also returns that count."""
    mats = []
    for m in bf.MARKETS:
        d = pd.read_parquet(bf.OUT / 'shadow' / f'{m}.parquet', columns=['date', 'candidate', 'factor', 'net_return'])
        d = d[(d.candidate == 'original') & d.date.between(*CLUSTER_YEAR)]
        if d.date.nunique() < 200:
            continue
        r = d.pivot(index='date', columns='factor', values='net_return')
        mats.append(r.sub(r.mean(axis=1), axis=0).corr())
    return sum(mats) / len(mats), len(mats)


def ward_tree(c):
    return linkage(squareform(np.sqrt(2 * (1 - c).clip(lower=0)).to_numpy(), checks=False), 'ward')


def corr_clusters(k=4):
    """Ward clusters of residual_corr() with distance sqrt(2 (1 - correlation))."""
    c, used = residual_corr()
    labels = fcluster(ward_tree(c), k, criterion='maxclust')
    groups = {}
    for f, l in zip(c.index, labels):
        groups.setdefault(f'cluster{l}', []).append(f)
    return groups, used


def group_choices(gains, quarter, mapping):
    """Each factor gets its group's B-rule choice from the group's mean evidence."""
    s = bf.evidence(gains, quarter, 2)
    if s is None:
        return None
    s = s.assign(group=s.index.map(mapping))
    score = s.groupby('group')[bf.CANDIDATES].mean()
    pick = pd.Series(bf.pick(score), index=score.index)
    return s.group.map(pick)


def run(plan):
    gains, mgains, starts = bf.load(plan)
    choices, _ = bf.decide(mgains, gains, starts)          # B (market level, as the study) and B_f
    clusters, used = corr_clusters()
    factors = sorted(gains['sp500'].index.get_level_values('factor').unique())
    assert sorted(as_map(FAMILY8)) == factors and sorted(as_map(FAMILY4)) == factors
    groupings = {'family4': as_map(FAMILY4), 'corr4': as_map(clusters), 'family8': as_map(FAMILY8)}
    for name, mapping in groupings.items():
        col = []
        for (market, quarter), part in choices.groupby(['market', 'quarter'], sort=False):
            c = group_choices(gains[market], quarter, mapping)
            col.append(part.factor.map(c) if c is not None else pd.Series('original', index=part.index))
        choices[name] = pd.concat(col).reindex(choices.index).fillna('original')
    choices = choices.rename(columns={'B_f': 'per_factor'})
    tags = ['family4', 'corr4', 'family8', 'per_factor']
    t = lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    shadow = {tag: bf.shadow_gain(choices, gains, tag) for tag in ['B', *tags]}
    keep = [not (q == '2026Q2' or (m == 'star50' and q == '2020Q3')) for m, q in shadow['B'].index]
    rows = []
    for tag in ['B', *tags]:
        x, b = shadow[tag][keep], shadow['B'][keep]
        d = x - b
        early = d[d.index.get_level_values(1) <= '2022Q2']
        late = d[d.index.get_level_values(1) > '2022Q2']
        groups = {'B': 1, 'family4': 4, 'corr4': 4, 'family8': 8, 'per_factor': 41}[tag]
        rows.append({'unit': tag, 'groups': groups, 'quarters': len(x), 'vs_A_pp': x.mean() * 100, 't_vs_A': t(x),
                     'vs_B_pp': d.mean() * 100, 't_vs_B': t(d) if tag != 'B' else np.nan,
                     'markets_positive_vs_B': int((d.groupby(level=0).mean() > 0).sum()) if tag != 'B' else np.nan,
                     'vs_B_to_2022Q2_pp': early.mean() * 100, 'vs_B_from_2022Q3_pp': late.mean() * 100,
                     'share_factor_quarters_not_B': float((choices[tag] != choices.B).mean())})
    summary = pd.DataFrame(rows)
    per_market = pd.DataFrame({tag: (shadow[tag][keep] - shadow['B'][keep]).groupby(level=0).mean() * 100 for tag in tags})
    persistence = []
    for (name, mapping), (window, evidence) in [(item, w) for item in {**groupings, 'per_factor': {f: f for f in factors}}.items()
                                                for w in [(2, 'two_quarter'), (None, 'long_run')]]:
        for scope in ['ALL', *bf.MARKETS]:
            xs, ys = [], []
            for m, g in gains.items():
                if scope not in ('ALL', m):
                    continue
                grouped = g.assign(group=g.index.get_level_values('factor').map(mapping)).groupby(
                    [g.index.get_level_values('quarter'), 'group'])[bf.CANDIDATES].mean()
                grouped.index.names = ['quarter', 'factor']
                for q in bf.quarters(grouped):
                    x = bf.evidence(grouped, q, window)
                    if x is not None:
                        xs.append(bf.deviation(x).to_numpy().ravel())
                        ys.append(bf.deviation(grouped.loc[q].loc[x.index]).to_numpy().ravel())
            persistence.append({'unit': name, 'evidence': evidence, 'scope': scope, 'pairs': int(sum(len(x) for x in xs)),
                                'corr_next_quarter_deviation': float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])})
    persistence = pd.DataFrame(persistence)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS / 'summary.csv', index=False)
    per_market.to_csv(RESULTS / 'per_market_vs_B.csv')
    persistence.to_csv(RESULTS / 'persistence.csv', index=False)
    pd.DataFrame([{'grouping': n, 'group': g, 'factors': ' '.join(fs)} for n, gr in
                  [('family4', FAMILY4), ('corr4', clusters), ('family8', FAMILY8)] for g, fs in gr.items()]).to_csv(
        RESULTS / 'groups.csv', index=False)
    choices.to_csv(RESULTS / 'choices.csv', index=False)
    pd.set_option('display.width', 250)
    print(f'corr4 clusters from 2019 residual returns of {used} markets:')
    for g, fs in clusters.items():
        print(f'  {g} ({len(fs)}): {" ".join(fs)}')
    print(summary.round(3).to_string(index=False))
    print(per_market.round(2).to_string())
    print(persistence.pivot_table(index='scope', columns=['evidence', 'unit'], values='corr_next_quarter_deviation').round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    args = p.parse_args()
    run(json.loads((ROOT / args.plan).read_text()))


if __name__ == '__main__':
    main()
