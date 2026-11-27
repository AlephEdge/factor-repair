#!/usr/bin/env python3
"""How one M6_q weight is computed, step by step, on real data (CSI 300, liq20), plus a figure.
Reads v5_long's shadow accounts and weights read-only; writes results/ in this folder."""
from __future__ import annotations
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('v5_long_train', HERE.parent / 'v5_long' / 'train.py')
tr = importlib.util.module_from_spec(spec)
sys.modules['v5_long_train'] = tr
spec.loader.exec_module(tr)
MARKET, DIM, DAY = 'csi300', 'liq20', '2023-04-03'


def main():
    plan = json.loads((ROOT / 'configs/unified_benchmark.json').read_text())
    table = tr.load_table(plan, 63)
    t = table[table.market == MARKET].set_index('date')
    spread = tr.sm.spreads(tr.shadow_accounts(MARKET))[DIM]
    spread.index = pd.to_datetime(spread.index)
    s = spread.reindex(t.index).fillna(0.0)                       # daily high-minus-low spread
    m = s.rolling(126).mean().shift(2)                              # momentum through t-2
    q = m.abs().expanding(250).quantile(0.9)                        # 90th percentile of past |m|
    w_daily = (m / q).clip(-1, 1)
    saved = pd.read_csv(tr.OUT / 'm6_q' / 'weights.csv', parse_dates=['date'])
    saved = saved[saved.market == MARKET].set_index('date')[f'w_{DIM}']
    day = pd.Timestamp(DAY)
    i = t.index.get_loc(day)
    window = s.iloc[i - 127:i - 1]                                  # the 126 days ending two days before
    history = m.iloc[:i + 1].abs().dropna()
    print(f'{MARKET} {DIM} on {DAY}')
    print(f'  momentum m = mean of {len(window)} daily spreads {window.index[0].date()} .. {window.index[-1].date()} '
          f'= {window.mean() * 1e4:+.2f} bp/day (stored {m.loc[day] * 1e4:+.2f}); cumulative {window.sum() * 100:+.1f}%')
    print(f'  history of |m|: {len(history)} days from {history.index[0].date()}; median {history.median() * 1e4:.2f}, '
          f'75% {history.quantile(.75) * 1e4:.2f}, 90% {history.quantile(.9) * 1e4:.2f}, max {history.max() * 1e4:.2f} bp/day')
    print(f'  weight = clip({m.loc[day] * 1e4:+.2f} / {q.loc[day] * 1e4:.2f}) = {w_daily.loc[day]:+.3f}  (M6_q file: {saved.loc[day]:+.3f})')
    # M6_q keeps each quarter's first-day weight (0 when it cannot be computed yet) for the whole quarter.
    held = w_daily.fillna(0.0).groupby(t.index.to_period('Q')).transform(lambda x: x.iloc[0])
    print('  max |recomputed quarterly weight - M6_q file| over all days:', float(np.abs(held - saved).max()))
    on = t.online
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(s.index, s.cumsum() * 100, color='#2b6cb0')
    axes[0].set_title(f'1. Cumulative daily spread, high-minus-low {DIM} account ({MARKET}): falling = low liquidity winning',
                      loc='left', fontsize=11)
    axes[0].set_ylabel('%')
    axes[1].plot(m.index, m * 1e4, color='#2b6cb0', label='momentum m: mean spread of the last 126 days')
    axes[1].plot(q.index, q * 1e4, color='#c53030', ls='--', label='+/- q: 90th percentile of past |m|')
    axes[1].plot(q.index, -q * 1e4, color='#c53030', ls='--')
    axes[1].axhline(0, color='black', lw=.7)
    axes[1].set_ylabel('bp per day')
    axes[1].set_title('2. Momentum and its own yardstick', loc='left', fontsize=11)
    axes[1].legend(fontsize=9, loc='lower left')
    axes[2].plot(w_daily.index, w_daily, color='#999999', lw=.8, label='m / q, clipped to [-1, 1] (daily)')
    axes[2].plot(held.index[on], held[on], color='#2a9d8f', lw=2, drawstyle='steps-post', label='M6_q: fixed on each quarter\'s first day')
    axes[2].axhline(0, color='black', lw=.7)
    axes[2].axvline(day, color='#c8862a', ls=':', lw=1.5)
    axes[2].annotate(f'{DAY}: {m.loc[day] * 1e4:+.2f} / {q.loc[day] * 1e4:.2f} = {w_daily.loc[day]:+.2f}', (day, w_daily.loc[day]),
                     xytext=(10, -25), textcoords='offset points', fontsize=9, color='#c8862a')
    axes[2].set_ylim(-1.1, 1.1)
    axes[2].set_ylabel('weight w')
    axes[2].set_title('3. Weight: + bets on high liquidity, - on low liquidity; |w| = conviction', loc='left', fontsize=11)
    axes[2].legend(fontsize=9, loc='upper left')
    for ax in axes:
        ax.grid(alpha=.25)
    fig.tight_layout()
    (HERE / 'results').mkdir(exist_ok=True)
    fig.savefig(HERE / 'results' / 'weight_liq20_csi300.png', dpi=130)
    print('Saved', HERE / 'results' / 'weight_liq20_csi300.png')


if __name__ == '__main__':
    main()
