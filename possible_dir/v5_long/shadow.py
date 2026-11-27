#!/usr/bin/env python3
"""v5_long shadow accounts for the two new style dimensions (liq60, vol60), high and low.

Exactly b_ml_v2's shadow accounts: (F) * (1 + 0.5 * gt/lt(x, 0)) on the 41 factor sleeves,
from the panel start in 2018 (STAR 50 from its launch), holdings carried across quarters and
only labels settled inside each quarter counted. The other dimensions' accounts are reused
from runs/b_ml_v2/shadow. --check reruns liq20's two accounts on SSE 50 with this code and
compares them with b_ml_v2's, day by day.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios
from factor_repair.expressions import evaluate
from scripts import run_unified_study as study
from scripts.analysis.evaluate_typed_repair_gp import make_quarter_view

spec = importlib.util.spec_from_file_location('b_ml_v2_shadow', HERE.parent / 'b_ml_v2' / 'shadow.py')
v2shadow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2shadow)                  # read-only: history_frame, frozen_directions

OUT = ROOT / 'runs' / 'v5_long' / 'shadow'
RAW = ROOT / 'runs' / 'v5_long' / 'raw'
NEW = {'liq60': 'B_ml v5_long 60-day mean traded amount rank', 'vol60': 'B_ml v5_long 60-day volatility rank'}
CANDIDATES = {f'{d}_{side}': (d, op) for d in NEW for side, op in [('high', 'gt'), ('low', 'lt')]}
CHECK = {'liq20_high': ('liquidity', 'gt'), 'liq20_low': ('liquidity', 'lt')}


def expression(factor, column, op):
    return f'({factor}) * (1 + 0.5 * {op}({column}, 0))'


def shadow_returns(hist, cfg, candidates):
    """Settled daily net returns of each candidate's 41-sleeve account, carried across quarters."""
    evaluator = Evaluator(Panel(hist, {'continuous': hist}, {}, {}), cfg)
    evaluator.set_factor_directions(v2shadow.frozen_directions())
    environment = evaluator.env('continuous')
    states = {c: None for c in candidates}
    quarters = hist.date.dt.to_period('Q').astype(str).to_numpy()
    parts = []
    for quarter in sorted(set(quarters)):
        view = make_quarter_view(hist, quarter, quarters)
        env = {k: v[view.full_mask] for k, v in environment.items()}
        for c, (column, op) in candidates.items():
            signals = np.array([evaluate(expression(f, column, op), env) for f in cfg.factors])
            account = average_long_only_portfolios(view.full_frame, signals, cfg,
                                                   initial_states=states[c], return_terminal_states=True)
            states[c] = account.attrs['terminal_states']
            settled = account.loc[account.index <= view.settled_frame.date.max(), ['net_return', 'benchmark_return']]
            parts.append(settled.assign(candidate=c, quarter=quarter).rename_axis('date').reset_index())
    return pd.concat(parts, ignore_index=True)


def run_market(plan, market, check):
    began = time.time()
    cfg = study.configuration(plan, market)
    hist = v2shadow.history_frame(plan, market, cfg, '2018-01-01')
    raw = pd.read_parquet(RAW / f'{market}.parquet')
    raw['date'] = pd.to_datetime(raw.date).astype(hist.date.dtype)
    hist = hist.merge(raw, on=['date', 'asset'], how='left', validate='one_to_one')
    hist[list(NEW)] = hist[list(NEW)].fillna(0.0)
    cfg = replace(cfg, features={**cfg.features, **NEW})
    daily = shadow_returns(hist, cfg, CHECK if check else CANDIDATES)
    if check:
        theirs = pd.read_parquet(ROOT / 'runs/b_ml_v2/shadow' / f'{market}.parquet')
        theirs['date'] = pd.to_datetime(theirs.date)
        mine = daily.assign(date=pd.to_datetime(daily.date))
        merged = mine.merge(theirs, on=['date', 'candidate'], suffixes=('', '_v2'), validate='one_to_one')
        gap = float(np.abs(merged.net_return - merged.net_return_v2).max())
        print(f'{market} check: {len(merged)} account-days, max |this code - b_ml_v2| = {gap:.1e}', flush=True)
        if len(merged) != len(mine) or gap > 1e-12:
            raise SystemExit('the shadow code does not reproduce b_ml_v2')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(OUT / f'{market}.parquet', index=False)
    print(f'{market}: {len(CANDIDATES)} accounts from {hist.date.min().date()}, {time.time() - began:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    p.add_argument('--markets', nargs='+')
    p.add_argument('--check', action='store_true', help="rerun liq20's accounts and compare them with b_ml_v2")
    args = p.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    for market in args.markets or (['sse50'] if args.check else list(plan['markets'])):
        run_market(plan, market, args.check)


if __name__ == '__main__':
    main()
