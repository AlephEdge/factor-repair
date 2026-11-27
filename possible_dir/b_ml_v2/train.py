#!/usr/bin/env python3
"""Train the B_ml v2 style-timing model on all six markets and write daily style tilts.

Writes runs/b_ml_v2/<model>/: forecasts.csv, training_log.csv, skill.csv and, per market,
g_style.parquet (date, asset, g_style) for the online period. --choose compares the
out-of-sample skill of s0 and s1 and records which one the combination replay uses.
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
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(HERE)]
from factor_repair.sources import save_json
import style_model as sm

OUT = ROOT / 'runs' / 'b_ml_v2'


def as_dates(values):
    return pd.to_datetime(values).astype('datetime64[ns]')


def load_table(plan):
    """Pooled daily table of the six markets over each market's shadow-account history."""
    spreads, dates, states, shorts = {}, {}, {}, {}
    for m in sm.MARKETS:
        shadow = pd.read_parquet(OUT / 'shadow' / f'{m}.parquet')
        shadow['date'] = as_dates(shadow.date)
        spreads[m] = sm.spreads(shadow)
        files = sorted(glob.glob(str(ROOT / plan['data_root'] / 'panels' / m / 'panel-*.parquet')))
        columns = ['date', 'eligible', 'label_valid', 'target', 'liquidity', 'volatility']
        panel = pd.concat([pq.read_table(f, columns=columns).to_pandas() for f in files], ignore_index=True)
        panel['date'] = as_dates(panel.date)
        panel = panel[panel.date.between(shadow.date.min(), shadow.date.max())]
        dates[m] = pd.DatetimeIndex(np.sort(panel.date.unique()))
        states[m] = sm.market_state_features(panel)
        short = pd.read_parquet(OUT / 'raw' / f'{m}_market.parquet')
        short['date'] = as_dates(short.date)
        shorts[m] = short.set_index('date')
    cross = sm.cross_market(spreads, dates)
    return pd.concat([sm.market_table(m, dates[m], spreads[m], states[m], shorts[m], cross[m],
                                      plan['markets'][m]['start']) for m in sm.MARKETS], ignore_index=True)


def write_tilts(plan, out, dest):
    """Daily stock tilt g = sum_k w_k x_k / max(1, sum_k |w_k|) for each market's online rows."""
    for m in sm.MARKETS:
        x = pd.read_parquet(OUT / 'raw' / f'{m}.parquet')
        x['date'] = as_dates(x.date)
        x = x[x.date >= pd.Timestamp(plan['markets'][m]['start'])]
        w = out[out.market == m].set_index('date')[[f'w_{k}' for k in sm.DIMS]]
        g = sm.tilt(w.reindex(x.date).to_numpy(), x[sm.DIMS].to_numpy(float))
        (dest / m).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'date': x.date.to_numpy(), 'asset': x.asset.to_numpy(),
                      'g_style': g.astype(np.float32)}).to_parquet(dest / m / 'g_style.parquet', index=False)


def train(plan, kind):
    began = time.time()
    table = load_table(plan)
    out, log = sm.walk_forward(table, kind)
    dest = OUT / kind
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / 'forecasts.csv', index=False)
    log.to_csv(dest / 'training_log.csv', index=False)
    skill = sm.skill(out)
    skill.to_csv(dest / 'skill.csv', index=False)
    write_tilts(plan, out, dest)
    a = skill.iloc[0]
    fit = log[log.status == 'fit']
    lam = fit[[f'lambda_{k}' for k in sm.DIMS]].mean()
    print(f'{kind}: {len(fit)} refits, {time.time() - began:.0f}s. Out-of-sample Spearman, mean of 6 dimensions: '
          f'model {a.model_mean:+.3f} vs baseline {a.base_mean:+.3f} ({int(a.months)} market-months); '
          f'style payoff {a.model_payoff_bp:+.2f}bp/day vs B-like {a.base_payoff_bp:+.2f}bp/day', flush=True)
    print('  mean lambda per dimension:', ', '.join(f'{k} {v:.2f}' for k, v in zip(sm.DIMS, lam)), flush=True)


def choose():
    """Rule fixed before any replay: the combination uses the model with higher pooled skill."""
    skill = {k: float(pd.read_csv(OUT / k / 'skill.csv').query("scope == 'ALL'").model_mean.iloc[0]) for k in ['s0', 's1']}
    choice = max(skill, key=skill.get)
    save_json(OUT / 'choice.json', {'combo_style_model': choice, 'pooled_spearman_mean': skill,
                                    'rule': 'higher pooled out-of-sample Spearman (mean of the 6 dimensions)'})
    print(f'combination uses {choice}: {skill}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    p.add_argument('--model', choices=['s0', 's1'])
    p.add_argument('--choose', action='store_true', help='pick the style model for the combination replay')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    with threadpool_limits(limits=args.threads):
        if args.model:
            train(plan, args.model)
        if args.choose:
            choose()


if __name__ == '__main__':
    main()
