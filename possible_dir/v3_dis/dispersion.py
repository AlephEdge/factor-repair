#!/usr/bin/env python3
"""v3_dis new raw-data features: what the cross-sectional ranks discard.

For each market and day, among the day's eligible stocks and from data through yesterday's
close (the timing of v2's ranks):
- disp_<k>: dispersion of style characteristic k (liq1, liq5, liq20, vol1, vol5, vol20), the
  mean log value of the above-median half minus that of the below-median half;
- level_vol20, level_liq20: the median log 20-day volatility and traded amount.
Each is then a z-score against the market's own history up to that day (expanding, at least
MIN_HISTORY days), so only the past is used. Closes and amounts are read with b_ml_v2's
raw_features (imported read-only), which reproduces the panels' liquidity/volatility exactly.
Writes runs/v3_dis/dispersion/<market>.parquet (date + 8 features).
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

spec = importlib.util.spec_from_file_location('b_ml_v2_raw_features', HERE.parent / 'b_ml_v2' / 'raw_features.py')
v2raw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2raw)

OUT = ROOT / 'runs' / 'v3_dis' / 'dispersion'
DIMS = ['liq1', 'liq5', 'liq20', 'vol1', 'vol5', 'vol20']
EPSILON = 1e-4          # 1bp: a stock that did not move still has a finite log volatility
MIN_HISTORY = 250       # days of a market's own history before its z-score is defined
FEATURES = [f'disp_{k}' for k in DIMS] + ['level_vol20', 'level_liq20']


def characteristics(close, amount):
    """The six raw style characteristics per stock, known at today's open (as v2's ranks)."""
    returns = close.pct_change(fill_method=None)
    return {'liq1': amount.shift(1), 'liq5': amount.rolling(5, min_periods=5).mean().shift(1),
            'liq20': amount.rolling(20, min_periods=20).mean().shift(1),
            'vol1': returns.abs().shift(1), 'vol5': returns.rolling(5, min_periods=5).std().shift(1),
            'vol20': returns.rolling(20, min_periods=20).std().shift(1)}


def log_values(name, x):
    return np.log(x + EPSILON) if name.startswith('vol') else np.log(x.where(x > 0))


def dispersion(logx, eligible):
    """Mean of the above-median half minus mean of the below-median half, eligible stocks only."""
    x = logx.where(eligible & np.isfinite(logx))
    median = x.median(axis=1)
    return x.where(x.gt(median, axis=0)).mean(axis=1) - x.where(x.lt(median, axis=0)).mean(axis=1)


def causal_z(series, min_history=MIN_HISTORY):
    """z-score against the series' own values up to and including each day."""
    past = series.expanding(min_history)
    return (series - past.mean()) / past.std()


def market_features(close, amount, eligible):
    chars = characteristics(close, amount)
    out = {f'disp_{k}': causal_z(dispersion(log_values(k, x), eligible)) for k, x in chars.items()}
    for k in ['vol20', 'liq20']:
        out[f'level_{k}'] = causal_z(log_values(k, chars[k]).where(eligible).median(axis=1))
    return pd.DataFrame(out)[FEATURES]


def run_market(plan, market):
    files = sorted(glob.glob(str(ROOT / plan['data_root'] / 'panels' / market / 'panel-*.parquet')))
    panel = pd.concat([pq.read_table(f, columns=['date', 'asset', 'eligible']).to_pandas() for f in files],
                      ignore_index=True)
    panel['date'] = pd.to_datetime(panel.date)
    dates, _ = v2raw.calendar(plan, market)
    assets = sorted(panel.asset.unique())
    eligible = (panel.pivot(index='date', columns='asset', values='eligible')
                .reindex(index=dates, columns=assets).fillna(False).astype(bool))
    close, amount = v2raw.raw_close_amount(plan, market, assets, dates)
    features = market_features(close, amount, eligible)
    OUT.mkdir(parents=True, exist_ok=True)
    features.rename_axis('date').reset_index().to_parquet(OUT / f'{market}.parquet', index=False)
    first = features.dropna().index.min()
    print(f'{market}: {len(features)} days, all 8 features from {first.date() if pd.notna(first) else "never"}',
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    p.add_argument('--markets', nargs='+')
    args = p.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    for market in args.markets or list(plan['markets']):
        run_market(plan, market)


if __name__ == '__main__':
    main()
