#!/usr/bin/env python3
"""Execution-only cap ablation for A/B/M6_q; native decisions stay fixed."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('v19_v18', HERE.parent / 'v18_decision_lifetime/diagnose.py')
v18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v18)
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios

OUT = ROOT / 'runs/v19_loss_diagnosis/cap05'
VERSIONS = ['A', 'B', 'M6_q']


def source(market, version):
    folder, policy = (('unified_six_markets', 'original' if version == 'A' else 'market_state')
                      if version != 'M6_q' else ('v5_long/replay_m6_q', 'B_style_m6_q'))
    data = pd.read_csv(ROOT / f'runs/{folder}/{market}/daily.csv', parse_dates=['date'])
    return data[data.policy == policy].set_index('date').sort_index()


def run(plan, market, resume):
    began = time.monotonic()
    dest = OUT / market
    dest.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((v18.fingerprint(plan, market) + Path(__file__).read_text() + 'cap=.05').encode()).hexdigest()
    manifest = dest / 'protocol.json'
    if resume and manifest.exists() and json.loads(manifest.read_text()).get('input_fingerprint') == key:
        print(f'{market}: complete, fingerprint matches', flush=True)
        return
    native = v18.study.configuration(plan, market)
    new_plan = {**plan, 'daily_drop_fraction_of_holdings': .05}
    cfg = v18.study.configuration(new_plan, market)
    print(f'{market}: topk={cfg.topk}, n_drop={cfg.n_drop} ({cfg.n_drop / cfg.topk:.1%})', flush=True)
    frame = v18.rp.online_frame(plan, market, cfg)
    saved = pd.read_parquet(ROOT / f'runs/v5_long/m6_q/{market}/g_style.parquet')
    saved.date = pd.to_datetime(saved.date)
    g = saved.set_index(['date', 'asset']).reindex(pd.MultiIndex.from_frame(frame[['date', 'asset']])).g_style.to_numpy(float)
    if not np.isfinite(g).all():
        raise AssertionError('Missing saved M6 tilt')
    choices = pd.read_csv(ROOT / f'runs/unified_six_markets/{market}/base_operations.csv').set_index('quarter').candidate
    quarters = frame.date.dt.to_period('Q').astype(str)
    directions = v18.rp.frozen_directions()
    references = {v: source(market, v) for v in VERSIONS}
    states = {v: [None] * len(cfg.factors) for v in VERSIONS}
    results, checks = [], []
    for qi, quarter in enumerate(pd.unique(quarters)):
        idx = np.flatnonzero((quarters == quarter).to_numpy())
        part = frame.iloc[idx].reset_index(drop=True)
        ev = Evaluator(Panel(part, {'part': part}, {}, {}), cfg)
        ev.set_factor_directions(directions)
        env = ev.env('part')
        factors = np.array([env[f] for f in cfg.factors])
        tilts = {'A': np.zeros(len(part)), 'B': v18.b_tilt(part, str(choices.loc[quarter])), 'M6_q': g[idx]}
        for version in VERSIONS:
            signals = factors * (1 + .5 * tilts[version])
            result = average_long_only_portfolios(part, signals, cfg, initial_states=states[version], return_terminal_states=True)
            states[version] = result.attrs['terminal_states']
            results.append(result.reset_index().assign(market=market, version=version, cap=5, quarter=quarter))
            if qi == 0:
                baseline = average_long_only_portfolios(part, signals, native)
                ref = references[version].loc[baseline.index]
                for column in ['net_return', 'cost', 'turnover']:
                    error = float(np.max(np.abs(baseline[column] - ref[column])))
                    checks.append({'version': version, 'metric': column, 'scope': 'first_quarter_cap10', 'max_error': error})
                    if error > 2e-11:
                        raise AssertionError(f'{market}/{version}: reference mismatch {error}')
        if qi % 4 == 0:
            print(f'{market} through {quarter}: {time.monotonic()-began:.0f}s', flush=True)
    daily = pd.concat(results, ignore_index=True)
    if cfg.n_drop == native.n_drop:
        for version in VERSIONS:
            actual = daily[daily.version == version].set_index('date')
            ref = references[version]
            if not actual.index.equals(ref.index):
                raise AssertionError('Reference dates differ')
            for column in ['net_return', 'cost', 'turnover']:
                error = float(np.max(np.abs(actual[column] - ref[column])))
                checks.append({'version': version, 'metric': column, 'scope': 'identical_cap_full_history', 'max_error': error})
                if error > 2e-11:
                    raise AssertionError('Unchanged effective cap changed results')
    daily.to_parquet(dest / 'daily.parquet', index=False)
    pd.DataFrame(checks).to_csv(dest / 'validation.csv', index=False)
    manifest.write_text(json.dumps({'status': 'complete', 'market': market, 'input_fingerprint': key,
                                   'nominal_cap': .05, 'effective_cap': cfg.n_drop/cfg.topk,
                                   'n_drop': cfg.n_drop, 'topk': cfg.topk, 'seconds': time.monotonic()-began}, indent=2))
    print(f'{market}: COMPLETE ({time.monotonic()-began:.0f}s)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--markets', nargs='+')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    plan = json.loads((ROOT / 'configs/unified_benchmark.json').read_text())
    for market in args.markets or list(plan['markets']):
        if market not in plan['markets']:
            p.error(market)
        run(plan, market, args.resume)


if __name__ == '__main__':
    main()
