#!/usr/bin/env python3
"""Short-term stock liquidity/volatility ranks and market short-term features from raw bars.

Closes and traded amounts are read the way scripts/build_unified_panels.py reads them
(read-only), on the benchmark calendar from plan['raw_start'], so liq20/vol20 reproduce
the panel's liquidity/volatility columns. liq1/liq5/vol1/vol5 follow the same point-in-time
rule: data through yesterday's close, ranked among the day's eligible stocks in [-1, 1].
"""
from __future__ import annotations
import argparse
import glob
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from factor_repair.research_data import cross_rank

OUT = ROOT / 'runs' / 'b_ml_v2' / 'raw'
DIMS = ['liq1', 'liq5', 'liq20', 'vol1', 'vol5', 'vol20']
COMMUNITY = ROOT / 'data/vendor/qlib-cn-community-20260609/extracted'
MARKET_FEATURES = ['mvol1', 'mvol5', 'mvol1_ratio', 'mvol5_ratio', 'mliq1', 'mliq5']


def calendar(plan, market):
    """Benchmark trading days and adjusted closes, as the panel build uses them."""
    bench = pd.read_parquet(ROOT / plan['data_root'] / 'bars' / f"{plan['markets'][market]['benchmark']}.parquet")
    bench = bench.set_index('date')
    bench.index = pd.DatetimeIndex(bench.index)
    dates = bench.index[(bench.index >= plan['raw_start']) & (bench.index <= '2026-06-03')]
    return dates, bench.loc[dates, 'Adj Close']


def raw_close_amount(plan, market, assets, dates):
    """Adjusted close and raw traded amount per asset, read exactly as in build_unified_panels."""
    close, amount = {}, {}
    if plan['markets'][market]['country'] == 'cn':
        days = pd.to_datetime((COMMUNITY / 'calendars/day.txt').read_text().split())

        def feature(code, field):
            raw = np.fromfile(COMMUNITY / 'features' / code / f'{field}.day.bin', dtype='<f4')
            offset = int(raw[0])
            return pd.Series(raw[1:].astype(float), index=days[offset:offset + len(raw) - 1]).reindex(dates)

        for asset in assets:
            code = ('sh' if asset.endswith('.SS') else 'sz') + asset.split('.')[0]
            if (COMMUNITY / 'features' / code / 'close.day.bin').exists():
                close[asset], amount[asset] = feature(code, 'close'), feature(code, 'amount') * 1000
    else:
        for asset in assets:
            path = ROOT / plan['data_root'] / 'bars' / f'{asset}.parquet'
            if path.exists():
                d = pd.read_parquet(path).set_index('date').reindex(dates)
                close[asset] = d.Close * (d['Adj Close'] / d.Close)
                amount[asset] = d.Close * d.Volume
    frame = lambda values: pd.DataFrame(values, index=dates).reindex(columns=assets)
    return frame(close), frame(amount)


def stock_ranks(close, amount, eligible):
    """Six style dimensions, each known at today's open and ranked among eligible stocks."""
    returns = close.pct_change(fill_method=None)
    raw = {'liq1': amount.shift(1), 'liq5': amount.rolling(5, min_periods=5).mean().shift(1),
           'liq20': amount.rolling(20, min_periods=20).mean().shift(1),
           'vol1': returns.abs().shift(1), 'vol5': returns.rolling(5, min_periods=5).std().shift(1),
           'vol20': returns.rolling(20, min_periods=20).std().shift(1)}
    return {name: cross_rank(value, eligible) for name, value in raw.items()}


def market_short_term(bench_close, amount, eligible):
    """Index volatility shocks and market-wide traded amount shocks, through yesterday's close."""
    r = bench_close.pct_change(fill_method=None)
    vol21 = r.rolling(21, min_periods=21).std()
    total = amount.where(eligible).sum(axis=1, min_count=1)
    avg20 = total.rolling(20, min_periods=20).mean()
    f = pd.DataFrame({'mvol1': r.abs(), 'mvol5': r.rolling(5, min_periods=5).std()})
    f['mvol1_ratio'], f['mvol5_ratio'] = f.mvol1 / vol21, f.mvol5 / vol21
    f['mliq1'] = np.log(total / avg20)
    f['mliq5'] = np.log(total.rolling(5, min_periods=5).mean() / avg20)
    return f.shift(1)[MARKET_FEATURES]


def run_market(plan, market):
    files = sorted(glob.glob(str(ROOT / plan['data_root'] / 'panels' / market / 'panel-*.parquet')))
    panel = pd.concat([pq.read_table(f, columns=['date', 'asset', 'eligible', 'liquidity', 'volatility']).to_pandas()
                       for f in files], ignore_index=True)
    panel['date'] = pd.to_datetime(panel.date)
    dates, bench_close = calendar(plan, market)
    assets = sorted(panel.asset.unique())
    eligible = (panel.pivot(index='date', columns='asset', values='eligible')
                .reindex(index=dates, columns=assets).fillna(False).astype(bool))
    close, amount = raw_close_amount(plan, market, assets, dates)
    ranks = stock_ranks(close, amount, eligible)
    keys = pd.MultiIndex.from_frame(panel[['date', 'asset']])
    out = panel[['date', 'asset']].copy()
    for name in DIMS:
        out[name] = ranks[name].stack(future_stack=True).reindex(keys).fillna(0).to_numpy(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / f'{market}.parquet', index=False)
    market_short_term(bench_close, amount, eligible).rename_axis('date').reset_index().to_parquet(
        OUT / f'{market}_market.parquet', index=False)
    # The panel's 20-day columns were built from the same data and rule, so they must match.
    check = {name: float(np.abs(out[name].to_numpy(float) - panel[column].to_numpy(float)).max())
             for name, column in [('liq20', 'liquidity'), ('vol20', 'volatility')]}
    print(f'{market}: {len(out)} rows; max |recomputed - panel| liq20 {check["liq20"]:.2e}, '
          f'vol20 {check["vol20"]:.2e}', flush=True)
    return check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    p.add_argument('--markets', nargs='+')
    args = p.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    worst = max(max(run_market(plan, m).values()) for m in args.markets or list(plan['markets']))
    if worst > 1e-6:
        raise SystemExit(f'recomputed 20-day ranks differ from the panel by up to {worst:.2e}')


if __name__ == '__main__':
    main()
