#!/usr/bin/env python3
"""Diagnostic: is volatility worth betting on at the quarterly scale? M6_q split into its
liquidity half (L3_q: liq5, liq20, liq60) and its volatility half (V3_q: vol5, vol20, vol60).

Everything else is M6_q's: 126-day momentum scaled by its past 90th percentile, fixed on each
quarter's first trading day, tilt g = sum_k w_k rank_k / max(1, sum_k |w_k|), A * (1 + 0.5 g),
the study's executor. v5_long's code is frozen for the out-of-sample test, so it is imported
read-only and only its output directory is redirected (runs/persistence_diag). Paired quarterly
comparison with B and M6_q, final returns through May and March 2026, and a figure.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'quantaleph-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V5 = HERE.parent / 'v5_long'
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tr = load_module('v5_long_train', V5 / 'train.py')
rp = load_module('v5_long_replay', V5 / 'replay.py')
sm, mo = tr.sm, tr.mo
OUT = ROOT / 'runs' / 'persistence_diag'
rp.OUT = OUT                                   # replay reads g_style from here and fingerprints v5_long's code
VERSIONS = {'l3_q': ['liq5', 'liq20', 'liq60'], 'v3_q': ['vol5', 'vol20', 'vol60']}
NAMES = {'sp500': 'S&P 500', 'nasdaq100': 'Nasdaq 100', 'csi300': 'CSI 300',
         'star50': 'STAR 50', 'sse50': 'SSE 50', 'csi1000': 'CSI 1000'}


def weights(plan):
    table = tr.load_table(plan, tr.HORIZON)
    complete = np.isfinite(table[sm.feature_columns(table)].to_numpy(float)).all(axis=1)
    daily = mo.momentum_weights(table)
    for tag, dims in VERSIONS.items():
        w = mo.hold_quarterly(table, mo.keep_only(daily, dims))
        out = tr.output_frame(table, w, complete)
        dest = OUT / tag
        dest.mkdir(parents=True, exist_ok=True)
        out.to_csv(dest / 'weights.csv', index=False)
        skill = sm.skill(out)
        skill.to_csv(dest / 'skill.csv', index=False)
        tr.write_tilts(plan, out, dest)
        a = skill.iloc[0]
        print(f'{tag}: style payoff {a.model_payoff_bp:+.2f}bp/day (B-like {a.base_payoff_bp:+.2f})', flush=True)


def replay(plan):
    for tag in VERSIONS:
        output = OUT / f'replay_{tag}'
        for market in plan['markets']:
            rp.run_market(plan, market, tag, output, resume=True)
        for name in ['performance', 'quarterly', 'daily']:
            pd.concat([pd.read_csv(output / m / f'{name}.csv') for m in plan['markets']],
                      ignore_index=True).to_csv(output / f'{name}.csv', index=False)


def gains(path, policy):
    q = pd.read_csv(path)
    return q[(q.policy == policy) & ~q.partial_quarter].set_index(['market', 'quarter']).gain


def cumulative(path, policy, end=None):
    d = pd.read_csv(path, parse_dates=['date'])
    d = d[d.policy == policy]
    d = d if end is None else d[d.date <= end]
    return d.sort_values('date').groupby('market').net_return.apply(lambda r: (1 + r).prod() - 1)


def report(plan):
    t = lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    runs = {'B': (ROOT / 'runs/unified_six_markets', 'market_state'),
            'M6_q': (ROOT / 'runs/v5_long/replay_m6_q', 'B_style_m6_q'),
            'M2_q': (ROOT / 'runs/v5_long/replay_m2_q', 'B_style_m2_q'),
            'L3_q': (OUT / 'replay_l3_q', 'B_style_l3_q'),
            'V3_q': (OUT / 'replay_v3_q', 'B_style_v3_q')}
    g = {k: gains(p / 'quarterly.csv', pol) for k, (p, pol) in runs.items()}
    g['A'] = g['B'] * 0                         # gains are already measured against A
    rows = []
    pairs = [('L3_q', 'B'), ('V3_q', 'B'), ('M6_q', 'B'), ('L3_q', 'M6_q'), ('V3_q', 'M6_q'), ('L3_q', 'M2_q'),
             ('L3_q', 'A'), ('V3_q', 'A'), ('M6_q', 'A'), ('B', 'A')]
    for a, b in pairs:
        d = (g[a] - g[b]).dropna()
        per = d.groupby(level=0).mean() * 100
        # The two halves of the persistence study: through 2022Q2 and from 2022Q3.
        early = d[d.index.get_level_values('quarter') <= '2022Q2']
        late = d[d.index.get_level_values('quarter') > '2022Q2']
        rows.append({'comparison': f'{a} - {b}', 'mean_pp_per_quarter': d.mean() * 100, 't': t(d),
                     'markets_positive': int((per > 0).sum()), **{m: per.get(m, np.nan) for m in plan['markets']},
                     'to_2022Q2_pp': early.mean() * 100, 't_to_2022Q2': t(early),
                     'from_2022Q3_pp': late.mean() * 100, 't_from_2022Q3': t(late)})
    table = pd.DataFrame(rows)
    results = HERE / 'results'
    results.mkdir(exist_ok=True)
    table.to_csv(results / 'diag_liquidity_only.csv', index=False)
    finals = []
    for k, (p, pol) in runs.items():
        for end, label in [(None, 'to May 2026'), ('2026-03-31', 'to March 2026')]:
            c = cumulative(p / 'daily.csv', pol, end)
            finals.append({'version': k, 'through': label, **{m: c.get(m, np.nan) * 100 for m in plan['markets']}})
    finals = pd.DataFrame(finals)
    finals.to_csv(results / 'diag_liquidity_only_final.csv', index=False)
    pd.set_option('display.width', 250)
    print(table.round(2).to_string(index=False))
    print(finals.round(1).to_string(index=False))
    # Figure: A, B, M6_q, L3_q, V3_q cumulative returns per market.
    base = pd.read_csv(ROOT / 'runs/unified_six_markets/daily.csv', parse_dates=['date'])
    styles = {'A': ('#697383', '--'), 'B': ('#c8862a', '-'), 'M6_q': ('#2a9d8f', '-'), 'L3_q': ('#2b6cb0', '-'),
              'V3_q': ('#c53030', '-')}
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    for ax, (market, title) in zip(axes.flat, NAMES.items()):
        lines = {'A': base[(base.market == market) & (base.policy == 'original')].set_index('date').net_return.sort_index()}
        for k, (p, pol) in runs.items():
            if k == 'M2_q':
                continue
            d = pd.read_csv(p / 'daily.csv', parse_dates=['date'])
            lines[k] = d[(d.market == market) & (d.policy == pol)].set_index('date').net_return.sort_index()
        wealth = (1 + pd.DataFrame(lines)).cumprod() - 1
        for k, (color, ls) in styles.items():
            ax.plot(wealth.index, wealth[k], color=color, ls=ls, lw=1.8 if k in ('B', 'M6_q') else 1.4, label=k)
        final = wealth.iloc[-1]
        ax.text(.02, .97, '   '.join(f'{k} {final[k]:+.0%}' for k in styles), transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.8))
        ax.set_title(title, loc='left', fontweight='bold')
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=9, loc='lower right')
    fig.suptitle('M6_q split into liquidity (L3_q) and volatility (V3_q) dimensions · after costs', fontsize=15)
    fig.tight_layout()
    fig.savefig(results / 'diag_liquidity_only.png', dpi=140)
    print('Saved', results / 'diag_liquidity_only.png')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    p.add_argument('--report-only', action='store_true')
    args = p.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    if not args.report_only:
        weights(plan)
        replay(plan)
    report(plan)


if __name__ == '__main__':
    main()
