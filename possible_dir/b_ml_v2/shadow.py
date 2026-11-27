#!/usr/bin/env python3
"""Daily returns of shadow accounts for A and twelve single-condition style candidates.

Each of the six style dimensions (liq1, liq5, liq20, vol1, vol5, vol20) gives a "high" and
a "low" candidate, (F) * (1 + 0.5 * gt(x, 0)) and (F) * (1 + 0.5 * lt(x, 0)); liq20/vol20
are B's own four candidates. Accounts carry holdings across quarters and count only labels
settled inside each quarter, exactly as run_unified_study.candidate_evidence does.
--check replays B's candidates from 2019 and compares them with the original run.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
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

OUT = ROOT / 'runs' / 'b_ml_v2'
NEW_COLUMNS = {'liq1': 'traded amount yesterday', 'liq5': 'mean traded amount over 5 days',
               'vol1': 'absolute return yesterday', 'vol5': 'return standard deviation over 5 days'}
# style dimension -> panel column (liq20/vol20 are the panel's own liquidity/volatility)
DIMENSIONS = {'liq1': 'liq1', 'liq5': 'liq5', 'liq20': 'liquidity',
              'vol1': 'vol1', 'vol5': 'vol5', 'vol20': 'volatility'}
CANDIDATES = {f'{d}_{side}': (column, op) for d, column in DIMENSIONS.items()
              for side, op in [('high', 'gt'), ('low', 'lt')]}
B_NAMES = {'liq20_high': 'liquidity_high_soft', 'liq20_low': 'liquidity_low_soft',
           'vol20_high': 'volatility_high_soft', 'vol20_low': 'volatility_low_soft'}


def expression(factor, candidate):
    if candidate == 'original':
        return factor
    column, op = CANDIDATES[candidate]
    return f'({factor}) * (1 + 0.5 * {op}({column}, 0))'


def frozen_directions():
    return json.loads((ROOT / 'runs/unified_six_markets/factor_directions.json').read_text())['directions']


def history_frame(plan, market, cfg, start):
    """Panel rows from `start` (STAR 50 from its launch) whose labels settle by the plan end."""
    frame = study.load(plan, market, cfg)
    begin = max(start, plan['markets'][market]['start']) if market == 'star50' else start
    keep = frame.date.between(begin, plan['end']) & (frame.label_end <= pd.Timestamp(plan['end']))
    return frame[keep].reset_index(drop=True)


def with_style_columns(hist, cfg, market):
    """Attach the short-term ranks from raw_features.py and expose them to the formulas."""
    raw = pd.read_parquet(OUT / 'raw' / f'{market}.parquet', columns=['date', 'asset', *NEW_COLUMNS])
    hist = hist.merge(raw, on=['date', 'asset'], how='left', validate='one_to_one')
    hist[list(NEW_COLUMNS)] = hist[list(NEW_COLUMNS)].fillna(0.0)
    return hist, replace(cfg, features={**cfg.features, **NEW_COLUMNS})


def shadow_returns(hist, cfg, names):
    evaluator = Evaluator(Panel(hist, {'continuous': hist}, {}, {}), cfg)
    evaluator.set_factor_directions(frozen_directions())
    environment = evaluator.env('continuous')
    states = {c: None for c in names}
    quarters = hist.date.dt.to_period('Q').astype(str).to_numpy()
    parts = []
    for quarter in sorted(set(quarters)):
        view = make_quarter_view(hist, quarter, quarters)
        env = {k: v[view.full_mask] for k, v in environment.items()}
        for c in names:
            signals = np.array([evaluate(expression(f, c), env) for f in cfg.factors])
            account = average_long_only_portfolios(view.full_frame, signals, cfg,
                                                   initial_states=states[c], return_terminal_states=True)
            states[c] = account.attrs['terminal_states']
            settled = account.loc[account.index <= view.settled_frame.date.max(), ['net_return', 'benchmark_return']]
            parts.append(settled.assign(candidate=c, quarter=quarter).rename_axis('date').reset_index())
    return pd.concat(parts, ignore_index=True)


def run_market(plan, market, start, check):
    t = time.time()
    cfg = study.configuration(plan, market)
    hist, cfg = with_style_columns(history_frame(plan, market, cfg, start), cfg, market)
    names = ['original', *(B_NAMES if check else CANDIDATES)]
    daily = shadow_returns(hist, cfg, names)
    dest = OUT / ('shadow_check' if check else 'shadow')
    dest.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(dest / f'{market}.parquet', index=False)
    message = f'{market}: {len(names)} accounts from {hist.date.min().date()}, {time.time() - t:.0f}s'
    if check:
        mine = (1 + daily.pivot(index='date', columns='candidate', values='net_return')).groupby(
            lambda d: str(pd.Period(d, freq='Q'))).prod() - 1
        theirs = pd.read_csv(ROOT / f'runs/unified_six_markets/{market}/candidate_history.csv').pivot(
            index='quarter', columns='candidate', values='return')
        pairs = {'original': 'original', **B_NAMES}
        worst = max(float(np.abs(mine[a] - theirs.loc[mine.index, b]).max()) for a, b in pairs.items())
        message += f'; max |quarterly return - candidate_history| = {worst:.2e}'
    print(message, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    p.add_argument('--markets', nargs='+')
    p.add_argument('--start', default='2018-01-01', help='first panel date (default: the panel start)')
    p.add_argument('--check', action='store_true', help="B's four candidates from 2019, compared with the original run")
    args = p.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    for market in args.markets or list(plan['markets']):
        run_market(plan, market, '2019-01-01' if args.check else args.start, args.check)


if __name__ == '__main__':
    main()
