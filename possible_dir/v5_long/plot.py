#!/usr/bin/env python3
"""A, B and v5_long's six-dimension momentum rule (quarterly or smoothed updates, with and
without b_ml_v1's repair): quarter-end cumulative net returns after costs."""
import argparse
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'quantaleph-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = {'sp500': 'S&P 500', 'nasdaq100': 'Nasdaq 100', 'csi300': 'CSI 300',
         'star50': 'STAR 50', 'sse50': 'SSE 50', 'csi1000': 'CSI 1000'}
# tag: label, color
VARIANTS = {'m6_q': ('M6_q momentum rule, quarterly', '#2a9d8f'),
            'm6_s': ('M6_s momentum rule, smoothed daily', '#7b4fc4'),
            'combo_m6_q': ('M6_q + repair', '#2a9d8f'), 'combo_m6_s': ('M6_s + repair', '#7b4fc4'),
            'm2_q': ('M2_q momentum rule on liq20/vol20 only', '#e76f51')}


def returns(data, market, policy):
    part = data[(data.market == market) & (data.policy == policy)]
    return part.set_index(pd.to_datetime(part.date)).net_return.sort_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags', nargs='+', choices=list(VARIANTS))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    base = pd.read_csv(ROOT / 'runs/unified_six_markets/daily.csv')
    runs = {t: pd.read_csv(ROOT / 'runs/v5_long' / f'replay_{t}' / 'daily.csv') for t in args.tags}
    styles = {'A': ('A (original factors)', '#697383', '--', 2.0), 'B': ('B (quarterly condition)', '#c8862a', '-', 2.6),
              **{t: (VARIANTS[t][0], VARIANTS[t][1], '-', 2.2) for t in args.tags}}
    quarters = [str(q) for q in pd.period_range('2020Q1', '2026Q2', freq='Q')]
    x = np.arange(len(quarters))
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True)
    for ax, (market, title) in zip(axes.flat, NAMES.items()):
        lines = {'A': returns(base, market, 'original'), 'B': returns(base, market, 'market_state')}
        for tag, data in runs.items():
            replay_a = returns(data, market, 'original')
            if replay_a.empty:
                continue
            # Same rows, directions and executor, so A must match the original run day by day.
            if not replay_a.index.equals(lines['A'].index) or not np.allclose(replay_a, lines['A'], rtol=1e-10, atol=1e-12):
                raise ValueError(f'{market}: A differs between the original run and {tag}')
            lines[tag] = returns(data, market, f'B_style_{tag}')
        wealth = (1 + pd.DataFrame(lines)).cumprod() - 1
        values = wealth.groupby(wealth.index.to_period('Q').astype(str)).last().reindex(quarters)
        for key in wealth:
            label, color, style, width = styles[key]
            ax.plot(x, values[key].to_numpy(), color=color, ls=style, lw=width, marker='o', ms=3.2, label=label)
        final = wealth.iloc[-1]
        notes = [f'A {final.A:+.1%}    B {final.B:+.1%}']
        notes += [f'{styles[t][0]} {final[t]:+.1%}  ({(final[t] - final.B) * 100:+.1f}pp vs B)' for t in args.tags if t in final]
        ax.text(.02, .97, '\n'.join(notes), transform=ax.transAxes, va='top', fontsize=9.5, color='#333',
                bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=2))
        ax.set_title(title, loc='left', fontsize=14, fontweight='bold', pad=10)
        ax.axhline(0, color='#aaa', lw=.8)
        ax.axvspan(len(x) - 1.5, len(x) - .5, color='#eee', zorder=-1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(x, quarters, rotation=65, ha='right', fontsize=7.5)
        ax.tick_params(axis='x', labelbottom=True)
        ax.grid(axis='y', alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
        ax.margins(y=.12 + .05 * len(notes))
    handles = [plt.Line2D([], [], color=c, ls=s, lw=w, label=l) for l, c, s, w in styles.values()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .955), ncol=len(handles), frameon=False, fontsize=11)
    fig.supylabel('Cumulative net return', fontsize=13)
    fig.suptitle('B versus the six-dimension momentum rule · 41 equal-weight factor accounts · after costs', fontsize=17, y=.985)
    fig.text(.5, .018, 'Quarter-end cumulative returns. Each panel has its own percentage scale. 2026Q2 is through May.',
             ha='center', fontsize=10, color='#555')
    fig.tight_layout(rect=(.02, .04, 1, .93))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    fig.savefig(args.output.with_suffix('.svg'), metadata={'Date': None})
    print('Saved', args.output)


if __name__ == '__main__':
    main()
