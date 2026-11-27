#!/usr/bin/env python3
"""v5_long: the six-dimension momentum rule (no machine learning) and the daily stock tilts.

Style dimensions liq5, liq20, liq60, vol5, vol20, vol60. Each dimension's weight is
clip(m_k / q_k, -1, 1): m_k its mean daily style spread over the last 126 known days, q_k the
90th percentile of |m_k| over the market's own past (at least 250 days); see momentum.py.
--tag m6_q fixes the weights on each quarter's first trading day for the whole quarter (as B);
--tag m6_s updates them daily with a 21-day exponential smoothing (v6_ffn's M6); --tag m2_q is
the diagnostic M6_q restricted to B's own two dimensions (liq20, vol20).
Writes runs/v5_long/<tag>/: weights.csv, skill.csv (against 63-day outcomes), stability.csv and,
per market, g_style.parquet. load_table and write_tilts are also used by v6_ffn.
(The earlier machine-learning version of this folder was replaced on 2026-10-18; its outputs
stay in runs/v5_long/{s0,s1,s1_L,replay_*}, which v6_ffn compares with.)
"""
from __future__ import annotations
import argparse
import glob
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(HERE)]
from factor_repair.sources import save_json
import style_model as sm
import momentum as mo

V2_OUT = ROOT / 'runs' / 'b_ml_v2'          # ranks and shadow accounts of the kept dimensions, read-only
OUT = ROOT / 'runs' / 'v5_long'


def as_dates(values):
    return pd.to_datetime(values).astype('datetime64[ns]')


def shadow_accounts(m):
    """Daily settled returns of the high/low accounts of all six dimensions (v2's plus the new ones)."""
    old = pd.read_parquet(V2_OUT / 'shadow' / f'{m}.parquet')
    new = pd.read_parquet(OUT / 'shadow' / f'{m}.parquet')
    shadow = pd.concat([old, new], ignore_index=True)
    shadow['date'] = as_dates(shadow.date)
    return shadow


def load_table(plan, horizon=sm.HORIZON):
    """Pooled daily table of the six markets over each market's shadow-account history."""
    spreads, dates, states, shorts = {}, {}, {}, {}
    for m in sm.MARKETS:
        shadow = shadow_accounts(m)
        spreads[m] = sm.spreads(shadow)
        files = sorted(glob.glob(str(ROOT / plan['data_root'] / 'panels' / m / 'panel-*.parquet')))
        columns = ['date', 'eligible', 'label_valid', 'target', 'liquidity', 'volatility']
        panel = pd.concat([pq.read_table(f, columns=columns).to_pandas() for f in files], ignore_index=True)
        panel['date'] = as_dates(panel.date)
        panel = panel[panel.date.between(shadow.date.min(), shadow.date.max())]
        dates[m] = pd.DatetimeIndex(np.sort(panel.date.unique()))
        states[m] = sm.market_state_features(panel)
        short = pd.read_parquet(V2_OUT / 'raw' / f'{m}_market.parquet')
        short['date'] = as_dates(short.date)
        shorts[m] = short.set_index('date')
    cross = sm.cross_market(spreads, dates)
    tables = []
    for m in sm.MARKETS:
        table = sm.market_table(m, dates[m], spreads[m], states[m], shorts[m], cross[m], plan['markets'][m]['start'],
                                horizon)
        extra = pd.read_parquet(OUT / 'raw' / f'{m}_level.parquet')
        extra['date'] = as_dates(extra.date)
        tables.append(table.merge(extra, on='date', how='left', validate='one_to_one'))
    return pd.concat(tables, ignore_index=True)


def write_tilts(plan, out, dest):
    """Daily stock tilt g = sum_k w_k x_k / max(1, sum_k |w_k|) for each market's online rows."""
    for m in sm.MARKETS:
        x = pd.read_parquet(V2_OUT / 'raw' / f'{m}.parquet', columns=['date', 'asset', 'liq5', 'liq20', 'vol5', 'vol20'])
        new = pd.read_parquet(OUT / 'raw' / f'{m}.parquet')
        x = x.merge(new, on=['date', 'asset'], how='left', validate='one_to_one')
        x[['liq60', 'vol60']] = x[['liq60', 'vol60']].fillna(0.0)
        x['date'] = as_dates(x.date)
        x = x[x.date >= pd.Timestamp(plan['markets'][m]['start'])]
        w = out[out.market == m].set_index('date')[[f'w_{k}' for k in sm.DIMS]]
        g = sm.tilt(w.reindex(x.date).to_numpy(), x[sm.DIMS].to_numpy(float))
        (dest / m).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'date': x.date.to_numpy(), 'asset': x.asset.to_numpy(),
                      'g_style': g.astype(np.float32)}).to_parquet(dest / m / 'g_style.parquet', index=False)


SMOOTH, HORIZON = 21, 63
TAGS = ['m6_q', 'm6_s', 'm2_q']


def output_frame(table, weights, complete):
    """Weights plus outcomes in the layout of style_model.skill / stability."""
    out = table[['market', 'date', 'online']].copy()
    for j, k in enumerate(sm.DIMS):
        out[f'w_{k}'] = weights[:, j]
        out[f'y_{k}'], out[f'base_{k}'] = table[f'y_{k}'], table[f'base_{k}']
        # Scored on the days with complete features, the same months as the learned versions.
        out[f'f_{k}'] = np.where(complete, weights[:, j], np.nan)
    return out


def run(plan, tag):
    began = time.time()
    table = load_table(plan, HORIZON)
    complete = np.isfinite(table[sm.feature_columns(table)].to_numpy(float)).all(axis=1)
    daily = mo.momentum_weights(table)
    if tag == 'm6_q':
        weights = mo.hold_quarterly(table, daily)
    elif tag == 'm2_q':
        weights = mo.hold_quarterly(table, mo.keep_only(daily, ['liq20', 'vol20']))
    else:
        smoothed = sm.smooth(output_frame(table, daily, complete), SMOOTH)
        weights = smoothed[[f'w_{k}' for k in sm.DIMS]].to_numpy()
    out = output_frame(table, weights, complete)
    dest = OUT / tag
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / 'weights.csv', index=False)
    skill = sm.skill(out)
    skill.to_csv(dest / 'skill.csv', index=False)
    steady = sm.stability(out)
    steady.to_csv(dest / 'stability.csv', index=False)
    write_tilts(plan, out, dest)
    save_json(dest / 'settings.json', {'tag': tag, 'momentum_window': 126, 'quantile': mo.QUANTILE,
                                       'history': mo.HISTORY, 'update': f'daily, {SMOOTH}-day EWM' if tag == 'm6_s' else 'quarterly',
                                       'dimensions': ['liq20', 'vol20'] if tag == 'm2_q' else sm.DIMS})
    a = skill.iloc[0]
    mean = steady[steady.market == 'MEAN'].iloc[0]
    print(f'{tag}: {time.time() - began:.0f}s. Spearman(weight, 63-day outcome), mean of 6 dimensions '
          f'{a.model_mean:+.3f}; style payoff {a.model_payoff_bp:+.2f}bp/day vs B-like {a.base_payoff_bp:+.2f}bp/day '
          f'({int(a.months)} market-months)', flush=True)
    print('  sign flips per year:', ', '.join(f'{k} {mean[f"flips_{k}"]:.1f}' for k in sm.DIMS),
          f'| dominant bet changes per year {mean.dominant_changes:.1f}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    p.add_argument('--tag', choices=TAGS, required=True)
    args = p.parse_args()
    run(json.loads((ROOT / args.plan).read_text()), args.tag)


if __name__ == '__main__':
    main()
