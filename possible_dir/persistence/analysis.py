#!/usr/bin/env python3
"""How persistent are the style payoffs? If a style did well, for how long does it keep doing well?

Style payoff: the daily spread of a dimension's "high" minus "low" shadow account (B's formula,
costs and the 10%/day turnover limit included), for eight dimensions (liq1/5/20/60,
vol1/5/20/60) in six markets, 2018-2026 (STAR 50 from 2020-07). Shadow accounts are b_ml_v2's
and v5_long's; days whose label settles in the next quarter count as 0, as in b_ml_v2.

1. Lookback x horizon: Spearman between the mean spread over the last L known days (through t-2)
   and the mean spread over the next H days, L, H in {5, 21, 63, 126, 252}; sampled on each
   market's first trading day of every month; within-market standardized (timing), and pooled
   raw (timing plus each market's persistent premium).
2. Decay: past 21/63/126/252-day performance against each later month k = 1..12 separately.
3. Monthly autocorrelation of calendar-month spread returns, lags 1..12.
4. Quarter-to-quarter sign persistence and average run length of winning/losing quarters,
   against what independent quarters with the same win rate would give.
5. Does persistence depend on how strong and how old the current trend is? (also by half of the sample)
Noise floor: the future series of every market is shifted by one common random offset (>= 1
year, circular), which keeps each series' own autocorrelation and the cross-market co-movement
but breaks the timing link; 300 shifts give the 95th percentile of |rho| expected by chance.
Descriptive and in-sample. Results and figures in results/.
"""
from __future__ import annotations
import glob
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'quantaleph-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / 'results'
MARKETS = ['sp500', 'nasdaq100', 'csi300', 'star50', 'sse50', 'csi1000']
DIMS = ['liq1', 'liq5', 'liq20', 'liq60', 'vol1', 'vol5', 'vol20', 'vol60']
WINDOWS = [5, 21, 63, 126, 252]
LAG = 2                      # a spread return of day d is known at the open of d+1, plus one day of buffer
SHIFTS, MIN_SHIFT = 300, 252
RNG = np.random.default_rng(20261020)


def daily_spreads(plan):
    """market -> DataFrame (trading days x 8 dims) of daily high-minus-low spreads."""
    out = {}
    for m in MARKETS:
        shadow = pd.concat([pd.read_parquet(ROOT / 'runs/b_ml_v2/shadow' / f'{m}.parquet'),
                            pd.read_parquet(ROOT / 'runs/v5_long/shadow' / f'{m}.parquet')], ignore_index=True)
        shadow['date'] = pd.to_datetime(shadow.date)
        r = shadow.pivot(index='date', columns='candidate', values='net_return')
        files = sorted(glob.glob(str(ROOT / plan['data_root'] / 'panels' / m / 'panel-*.parquet')))
        dates = pd.DatetimeIndex(np.sort(pd.concat([pq.read_table(f, columns=['date']).to_pandas().date for f in files]).unique()))
        dates = dates[(dates >= r.index.min()) & (dates <= r.index.max())]
        s = pd.DataFrame({k: r[f'{k}_high'] - r[f'{k}_low'] for k in DIMS}).reindex(dates).fillna(0.0)
        out[m] = s
    return out


def month_starts(index):
    s = pd.Series(np.arange(len(index)), index=index)
    return s.groupby(index.to_period('M')).first().to_numpy()


def past_mean(x, L):
    """Mean over days t-L-1 .. t-2 (known at the open of t)."""
    return pd.Series(x).rolling(L).mean().shift(LAG).to_numpy()


def future_mean(x, start, length):
    """Mean over days t+start .. t+start+length-1."""
    return pd.Series(x).rolling(length).mean().shift(-(start + length - 1)).to_numpy()


def pooled(pairs, within=True):
    """Spearman of pooled (x, y) pairs from all markets; within=True z-scores each market first."""
    xs, ys = [], []
    for x, y in pairs:
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if len(x) < 6:
            continue
        if within:
            x, y = (x - x.mean()) / (x.std() or 1), (y - y.mean()) / (y.std() or 1)
        xs.append(x)
        ys.append(y)
    if not xs:
        return np.nan, 0
    x, y = np.concatenate(xs), np.concatenate(ys)
    return spearmanr(x, y)[0], len(x)


def cell(spreads, k, past, future, shifts=0):
    """rho of past vs future (both functions of a market's daily series) at monthly samples; with
    shifts > 0 also the 95th percentile of |rho| when the future series is shifted in time."""
    data = {}
    for m, s in spreads.items():
        x = s[k].to_numpy()
        idx = month_starts(s.index)
        data[m] = (past(x), future(x), idx)
    rho_w, n = pooled([(p[i], f[i]) for p, f, i in data.values()], within=True)
    rho_raw, _ = pooled([(p[i], f[i]) for p, f, i in data.values()], within=False)
    if not shifts:
        return rho_w, rho_raw, n, np.nan
    null = []
    for _ in range(shifts):
        pairs = []
        for p, f, i in data.values():
            shift = RNG.integers(MIN_SHIFT, max(MIN_SHIFT + 1, len(f) - MIN_SHIFT))
            pairs.append((p[i], np.roll(f, shift)[i]))
        null.append(abs(pooled(pairs, within=True)[0]))
    return rho_w, rho_raw, n, float(np.nanpercentile(null, 95))


def main():
    plan = json.loads((ROOT / 'configs/unified_benchmark.json').read_text())
    RESULTS.mkdir(parents=True, exist_ok=True)
    spreads = daily_spreads(plan)

    # 1. Lookback x horizon.
    rows = []
    for k in DIMS:
        for L in WINDOWS:
            for H in WINDOWS:
                w, raw, n, p95 = cell(spreads, k, lambda x, L=L: past_mean(x, L), lambda x, H=H: future_mean(x, 0, H),
                                      shifts=SHIFTS)
                rows.append({'dim': k, 'lookback': L, 'horizon': H, 'rho_within': w, 'rho_pooled_raw': raw,
                             'samples': n, 'null_p95': p95, 'beats_noise': abs(w) > p95})
        print('lookback x horizon done:', k, flush=True)
    grid = pd.DataFrame(rows)
    grid.to_csv(RESULTS / 'lookback_horizon.csv', index=False)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for ax, k in zip(axes.flat, DIMS):
        g = grid[grid.dim == k]
        mat = g.pivot(index='lookback', columns='horizon', values='rho_within').reindex(index=WINDOWS, columns=WINDOWS)
        sig = g.pivot(index='lookback', columns='horizon', values='beats_noise').reindex(index=WINDOWS, columns=WINDOWS)
        im = ax.imshow(mat.to_numpy(float), cmap='RdBu_r', vmin=-.35, vmax=.35)
        for i in range(len(WINDOWS)):
            for j in range(len(WINDOWS)):
                ax.text(j, i, f'{mat.iloc[i, j]:+.2f}' + ('*' if sig.iloc[i, j] else ''), ha='center', va='center', fontsize=8,
                        fontweight='bold' if sig.iloc[i, j] else 'normal')
        ax.set_xticks(range(len(WINDOWS)), WINDOWS)
        ax.set_yticks(range(len(WINDOWS)), WINDOWS)
        ax.set_xlabel('future horizon H (days)')
        ax.set_ylabel('past lookback L (days)')
        ax.set_title(k, loc='left', fontweight='bold')
    fig.colorbar(im, ax=axes, fraction=.015, pad=.01, label='Spearman rho (within market)')
    fig.suptitle('Does past style performance predict future performance?  (* = beyond the 95% noise floor)', fontsize=14)
    fig.savefig(RESULTS / 'lookback_horizon.png', dpi=140, bbox_inches='tight')
    plt.close(fig)

    # 2. Decay: past L days against each later month k separately.
    rows = []
    for k in DIMS:
        for L in [21, 63, 126, 252]:
            for month in range(1, 13):
                w, raw, n, p95 = cell(spreads, k, lambda x, L=L: past_mean(x, L),
                                      lambda x, month=month: future_mean(x, 21 * (month - 1), 21), shifts=100)
                rows.append({'dim': k, 'lookback': L, 'month_ahead': month, 'rho_within': w, 'rho_pooled_raw': raw,
                             'samples': n, 'null_p95': p95})
        print('decay done:', k, flush=True)
    decay = pd.DataFrame(rows)
    decay.to_csv(RESULTS / 'decay.csv', index=False)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
    colors = {21: '#9ecae1', 63: '#4292c6', 126: '#08519c', 252: '#08306b'}
    for ax, k in zip(axes.flat, DIMS):
        g = decay[decay.dim == k]
        for L, part in g.groupby('lookback'):
            ax.plot(part.month_ahead, part.rho_within, marker='o', ms=3, color=colors[L], label=f'past {L}d')
        band = g.groupby('month_ahead').null_p95.mean()
        ax.fill_between(band.index, -band, band, color='#ddd', zorder=-1, label='noise (95%)')
        ax.axhline(0, color='#555', lw=.8)
        ax.set_title(k, loc='left', fontweight='bold')
        ax.set_xlabel('month ahead (21-day blocks)')
        ax.set_xticks(range(1, 13, 2))
    axes[0, 0].set_ylabel('Spearman rho (within market)')
    axes[1, 0].set_ylabel('Spearman rho (within market)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('How long does a good past keep paying? Past performance vs each later month', fontsize=14)
    fig.tight_layout()
    fig.savefig(RESULTS / 'decay.png', dpi=140)
    plt.close(fig)

    # 3. Monthly autocorrelation (calendar months, within-market de-meaned).
    rows = []
    for k in DIMS:
        series = {m: s[k].groupby(s.index.to_period('M')).sum() for m, s in spreads.items()}
        for lag in range(1, 13):
            xs, ys = [], []
            for r in series.values():
                r = (r - r.mean()) / r.std()
                xs.append(r.to_numpy()[:-lag])
                ys.append(r.to_numpy()[lag:])
            x, y = np.concatenate(xs), np.concatenate(ys)
            rows.append({'dim': k, 'lag_months': lag, 'acf': float(np.corrcoef(x, y)[0, 1]), 'n': len(x),
                         'band': 2 / np.sqrt(len(x))})
    acf = pd.DataFrame(rows)
    acf.to_csv(RESULTS / 'monthly_acf.csv', index=False)
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharey=True)
    for ax, k in zip(axes.flat, DIMS):
        g = acf[acf.dim == k]
        ax.bar(g.lag_months, g.acf, color=np.where(g.acf > 0, '#2a9d8f', '#e76f51'))
        ax.axhline(0, color='#555', lw=.8)
        ax.fill_between([.5, 12.5], -g.band.iloc[0], g.band.iloc[0], color='#ddd', zorder=-1)
        ax.set_title(k, loc='left', fontweight='bold')
        ax.set_xlabel('lag (months)')
    fig.suptitle('Autocorrelation of monthly style payoffs (grey: ±2/√N)', fontsize=14)
    fig.tight_layout()
    fig.savefig(RESULTS / 'monthly_acf.png', dpi=140)
    plt.close(fig)

    # 4. Quarter-to-quarter sign persistence and run lengths (calendar quarters).
    rows = []
    for k in DIMS:
        same, total, runs, wins, quarters = 0, 0, [], 0, 0
        for m, s in spreads.items():
            q = s[k].groupby(s.index.to_period('Q')).sum()
            q = q.iloc[1:-1]                                   # drop partial first/last quarters
            sign = np.sign(q.to_numpy())
            same += int((sign[1:] == sign[:-1]).sum())
            total += len(sign) - 1
            wins += int((sign > 0).sum())
            quarters += len(sign)
            run = 1
            for a, b in zip(sign[:-1], sign[1:]):
                if a == b:
                    run += 1
                else:
                    runs.append(run)
                    run = 1
            runs.append(run)
        p = wins / quarters
        base = p ** 2 + (1 - p) ** 2                            # same-sign rate of independent quarters
        rows.append({'dim': k, 'quarters': quarters, 'win_rate': p, 'same_sign_next_quarter': same / total,
                     'independent_same_sign': base, 'mean_run_quarters': float(np.mean(runs)),
                     'independent_mean_run': 1 / (1 - base), 'longest_run': int(np.max(runs))})
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / 'quarter_runs.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    x = np.arange(len(DIMS))
    axes[0].bar(x - .2, runs.same_sign_next_quarter * 100, .4, color='#08519c', label='actual')
    axes[0].bar(x + .2, runs.independent_same_sign * 100, .4, color='#bbb', label='if quarters were independent')
    axes[0].set_xticks(x, DIMS)
    axes[0].set_ylabel('% of quarters with the same sign as the previous one')
    axes[0].set_ylim(30, 75)
    axes[0].legend(fontsize=8)
    axes[0].set_title('Does a winning (losing) quarter follow a winning (losing) one?', loc='left', fontsize=11)
    axes[1].bar(x - .2, runs.mean_run_quarters, .4, color='#08519c', label='actual')
    axes[1].bar(x + .2, runs.independent_mean_run, .4, color='#bbb', label='if quarters were independent')
    axes[1].set_xticks(x, DIMS)
    axes[1].set_ylabel('average run length (quarters)')
    axes[1].legend(fontsize=8)
    axes[1].set_title('How many quarters in a row does a style keep winning or losing?', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / 'quarter_runs.png', dpi=140)
    plt.close(fig)

    # 5. Does persistence depend on trend strength and age? (past 126 days vs next 63 days)
    rows = []
    for k in DIMS:
        frames = []
        for m, s in spreads.items():
            x = s[k].to_numpy()
            idx = month_starts(s.index)
            past = past_mean(x, 126)[idx]
            fut = future_mean(x, 0, 63)[idx]
            sign = np.sign(past)
            age = np.zeros(len(idx))
            for i in range(len(idx)):                          # months the current sign has lasted
                j = i
                while j > 0 and np.isfinite(past[j - 1]) and sign[j - 1] == sign[i]:
                    j -= 1
                age[i] = i - j + 1
            hist = pd.Series(np.abs(past)).expanding(12).median().to_numpy()   # strength vs own past
            frames.append(pd.DataFrame({'market': m, 'past': past, 'fut': fut, 'age': age,
                                        'strong': np.abs(past) > hist, 'has_hist': np.isfinite(hist)}))
        f = pd.concat(frames).dropna(subset=['past', 'fut'])
        f['signed'] = np.sign(f.past) * f.fut                  # payoff of betting the past sign
        for name, part in [('all', f), ('age 1-3 months', f[f.age <= 3]), ('age 4-8 months', f[(f.age > 3) & (f.age <= 8)]),
                           ('age 9+ months', f[f.age > 8]), ('weak (|past| below own median)', f[f.has_hist & ~f.strong]),
                           ('strong (|past| above own median)', f[f.has_hist & f.strong])]:
            rows.append({'dim': k, 'bucket': name, 'months': len(part), 'hit_rate': float((part.signed > 0).mean()),
                         'mean_signed_bp_day': float(part.signed.mean() * 1e4)})
    cond = pd.DataFrame(rows)
    cond.to_csv(RESULTS / 'trend_age_strength.csv', index=False)
    # Same hit rates in the two halves of the sample, to see whether the patterns are stable.
    rows = []
    for k in DIMS:
        frames = []
        for m, s in spreads.items():
            x = s[k].to_numpy()
            idx = month_starts(s.index)
            past, fut = past_mean(x, 126)[idx], future_mean(x, 0, 63)[idx]
            sign = np.sign(past)
            age = np.zeros(len(idx))
            for i in range(len(idx)):
                j = i
                while j > 0 and np.isfinite(past[j - 1]) and sign[j - 1] == sign[i]:
                    j -= 1
                age[i] = i - j + 1
            hist = pd.Series(np.abs(past)).expanding(12).median().to_numpy()
            frames.append(pd.DataFrame({'date': s.index[idx], 'past': past, 'fut': fut, 'age': age,
                                        'strong': np.abs(past) > hist, 'has_hist': np.isfinite(hist)}))
        f = pd.concat(frames).dropna(subset=['past', 'fut'])
        f['signed'] = np.sign(f.past) * f.fut
        for period, part in [('2018-2022H1', f[f.date < '2022-07-01']), ('2022H2-2026', f[f.date >= '2022-07-01'])]:
            rows.append({'dim': k, 'period': period, 'months': len(part), 'hit_all': (part.signed > 0).mean(),
                         'hit_young_1_3m': (part[part.age <= 3].signed > 0).mean(),
                         'hit_mature_4m_plus': (part[part.age > 3].signed > 0).mean(),
                         'hit_weak': (part[part.has_hist & ~part.strong].signed > 0).mean(),
                         'hit_strong': (part[part.has_hist & part.strong].signed > 0).mean()})
    halves = pd.DataFrame(rows)
    halves.to_csv(RESULTS / 'trend_age_strength_by_period.csv', index=False)
    buckets = ['all', 'age 1-3 months', 'age 4-8 months', 'age 9+ months', 'weak (|past| below own median)', 'strong (|past| above own median)']
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    width = .1
    for j, b in enumerate(buckets):
        g = cond[cond.bucket == b].set_index('dim').reindex(DIMS)
        axes[0].bar(np.arange(len(DIMS)) + (j - 2.5) * width, g.hit_rate * 100, width, label=b)
        axes[1].bar(np.arange(len(DIMS)) + (j - 2.5) * width, g.mean_signed_bp_day, width, label=b)
    axes[0].axhline(50, color='#555', lw=.8)
    axes[0].set_ylim(30, 80)
    axes[0].set_ylabel('% of months the next 63 days follow the past 126-day sign')
    axes[1].axhline(0, color='#555', lw=.8)
    axes[1].set_ylabel('mean payoff of betting the past sign (bp/day)')
    for ax in axes:
        ax.set_xticks(range(len(DIMS)), DIMS)
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].set_title('Persistence by trend age and strength', loc='left', fontsize=11)
    axes[1].set_title('What the persistence is worth', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / 'trend_age_strength.png', dpi=140)
    plt.close(fig)

    pd.set_option('display.width', 220)
    print('\n== within-market rho, lookback x horizon (mean over dims); * cells beyond noise')
    print(grid.groupby(['lookback', 'horizon']).rho_within.mean().unstack().round(3))
    print('\n== per dim: best cell and the 126->63 cell')
    for k in DIMS:
        g = grid[grid.dim == k]
        best = g.loc[g.rho_within.abs().idxmax()]
        c = g[(g.lookback == 126) & (g.horizon == 63)].iloc[0]
        print(f'{k}: best L{int(best.lookback)}->H{int(best.horizon)} {best.rho_within:+.3f} (noise {best.null_p95:.3f}); '
              f'126->63 within {c.rho_within:+.3f} (noise {c.null_p95:.3f}), pooled raw {c.rho_pooled_raw:+.3f}; '
              f'cells beyond noise {int(g.beats_noise.sum())}/25')
    print('\n== decay, past 126 days (within rho by month ahead)')
    print(decay[decay.lookback == 126].pivot(index='dim', columns='month_ahead', values='rho_within').reindex(DIMS).round(2))
    print('noise p95 (mean)', round(decay.null_p95.mean(), 3))
    print('\n== monthly ACF lags 1-6')
    print(acf.pivot(index='dim', columns='lag_months', values='acf').reindex(DIMS).iloc[:, :6].round(3), '\nband', round(acf.band.mean(), 3))
    print('\n== quarter runs'); print(runs.round(3).to_string(index=False))
    print('\n== trend age / strength (126 -> 63)')
    print(cond.pivot(index='dim', columns='bucket', values='hit_rate').reindex(DIMS)[buckets].round(3))
    print(cond.pivot(index='dim', columns='bucket', values='mean_signed_bp_day').reindex(DIMS)[buckets].round(2))


if __name__ == '__main__':
    main()
