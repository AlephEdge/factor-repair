#!/usr/bin/env python3
"""v5_long raw-data inputs: 60-day style ranks and the standardized market level of every window.

Per stock and day, known at the open (data through yesterday's close):
- liq60: 60-day mean traded amount; vol60: 60-day standard deviation of daily returns;
  both ranked in [-1, 1] among the day's eligible stocks, as b_ml_v2's ranks (whose
  liq5/liq20/vol5/vol20 are reused unchanged).
Per market and day, the standardized raw level of each window (liq5, liq20, liq60, vol5,
vol20, vol60): the median log value among eligible stocks, as a z-score against the market's
own history (expanding, at least 250 days). Closes and amounts are read with b_ml_v2's
raw_features; logs and z-scores use v3_dis/dispersion.py (both imported read-only).
Writes runs/v5_long/raw/<market>.parquet (date, asset, liq60, vol60) and <market>_level.parquet.
"""
from __future__ import annotations
import argparse
import glob
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dp = load_module('v3_dis_dispersion', HERE.parent / 'v3_dis' / 'dispersion.py')
v2raw = dp.v2raw                                   # b_ml_v2's raw_features
OUT = ROOT / 'runs' / 'v5_long' / 'raw'
NEW_DIMS = ['liq60', 'vol60']
WINDOWS = {'liq5': 5, 'liq20': 20, 'liq60': 60, 'vol5': 5, 'vol20': 20, 'vol60': 60}
LEVELS = [f'level_{k}' for k in WINDOWS]


def characteristics(close, amount):
    """Raw liquidity and volatility over 5, 20 and 60 days, known at today's open."""
    returns = close.pct_change(fill_method=None)
    out = {}
    for k, n in WINDOWS.items():
        x = amount.rolling(n, min_periods=n).mean() if k.startswith('liq') else returns.rolling(n, min_periods=n).std()
        out[k] = x.shift(1)
    return out


def stock_ranks(chars, eligible):
    return {k: v2raw.cross_rank(chars[k], eligible) for k in NEW_DIMS}


def market_levels(chars, eligible):
    """Median log value among eligible stocks, z-scored against the market's own past."""
    return pd.DataFrame({f'level_{k}': dp.causal_z(dp.log_values(k, x).where(eligible).median(axis=1))
                         for k, x in chars.items()})[LEVELS]


def run_market(plan, market):
    files = sorted(glob.glob(str(ROOT / plan['data_root'] / 'panels' / market / 'panel-*.parquet')))
    panel = pd.concat([pq.read_table(f, columns=['date', 'asset', 'eligible', 'liquidity', 'volatility']).to_pandas()
                       for f in files], ignore_index=True)
    panel['date'] = pd.to_datetime(panel.date)
    dates, _ = v2raw.calendar(plan, market)
    assets = sorted(panel.asset.unique())
    eligible = (panel.pivot(index='date', columns='asset', values='eligible')
                .reindex(index=dates, columns=assets).fillna(False).astype(bool))
    close, amount = v2raw.raw_close_amount(plan, market, assets, dates)
    chars = characteristics(close, amount)
    ranks = stock_ranks(chars, eligible)
    keys = pd.MultiIndex.from_frame(panel[['date', 'asset']])
    out = panel[['date', 'asset']].copy()
    for name in NEW_DIMS:
        out[name] = ranks[name].stack(future_stack=True).reindex(keys).fillna(0).to_numpy(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / f'{market}.parquet', index=False)
    levels = market_levels(chars, eligible)
    levels.rename_axis('date').reset_index().to_parquet(OUT / f'{market}_level.parquet', index=False)
    # The 20-day ranks rebuilt by the same rule must equal the panel's columns.
    check = {name: float(np.abs(v2raw.cross_rank(chars[name], eligible).stack(future_stack=True).reindex(keys)
                                .fillna(0).to_numpy(float) - panel[column].to_numpy(float)).max())
             for name, column in [('liq20', 'liquidity'), ('vol20', 'volatility')]}
    first = levels.dropna().index.min()
    print(f'{market}: {len(out)} rows; levels complete from {first.date()}; max |recomputed - panel| '
          f'liq20 {check["liq20"]:.1e}, vol20 {check["vol20"]:.1e}', flush=True)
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
