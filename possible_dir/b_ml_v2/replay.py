#!/usr/bin/env python3
"""Replay B_style (v2) with the study's executor and compare it with B.

s0 / s1: (F) * (1 + 0.5 * g_style), with g_style from train.py.
combo:   (F) * (1 + 0.5 * g_style) * (1 + 0.5 * g_F), the style model named in choice.json
         times b_ml_v1's m0_static factor repair.
Rows, directions, costs and the 10%-per-day replacement limit are those of B.
--report compares finished replays with B by paired quarterly gains and draws the figure.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(HERE)]
from factor_repair.sources import save_json
from scripts import run_unified_study as study
from scripts.analysis.evaluate_market_specific_operations import compound
from scripts.analysis.evaluate_online_policy_portfolio import continuous_accounts, performance as account_performance

OUT = ROOT / 'runs' / 'b_ml_v2'
REPAIR = ROOT / 'runs' / 'b_ml_v1' / 'm0_static'
C = 0.5


def frozen_directions():
    return json.loads((ROOT / 'runs/unified_six_markets/factor_directions.json').read_text())['directions']


def online_frame(plan, market, cfg):
    """The online rows of the unified study's replay (history from 2019, settled labels)."""
    frame = study.load(plan, market, cfg)
    spec = plan['markets'][market]
    start = max('2019-01-01', spec['start'] if market == 'star50' else '2019-01-01')
    keep = frame.date.between(start, plan['end']) & (frame.label_end <= pd.Timestamp(plan['end']))
    hist = frame[keep].reset_index(drop=True)
    return hist.loc[hist.date >= pd.Timestamp(spec['start'])].reset_index(drop=True)


def style_model(tag):
    return json.loads((OUT / 'choice.json').read_text())['combo_style_model'] if tag == 'combo' else tag


def inputs(market, tag):
    files = [OUT / style_model(tag) / market / 'g_style.parquet']
    return files + ([REPAIR / market / 'g_scores.parquet'] if tag == 'combo' else [])


def fingerprint(plan, market, directions, tag):
    digest = hashlib.sha256((study.input_fingerprint(plan, market, directions) + tag + str(C)).encode())
    for file in [*inputs(market, tag), HERE / 'style_model.py', HERE / 'train.py', Path(__file__)]:
        digest.update(file.read_bytes())
    return digest.hexdigest()


def run_market(plan, market, tag, output, resume):
    dest = output / market
    dest.mkdir(parents=True, exist_ok=True)
    directions = frozen_directions()
    key = fingerprint(plan, market, directions, tag)
    saved = dest / 'protocol.json'
    if resume and saved.exists() and json.loads(saved.read_text()).get('input_fingerprint') == key:
        print('Already complete:', market, flush=True)
        return
    print('Replaying', tag, market, flush=True)
    cfg = study.configuration(plan, market)
    online = online_frame(plan, market, cfg)
    added = {'g_style': 'B_ml v2 daily style tilt'}
    for file in inputs(market, tag):
        scores = pd.read_parquet(file)
        scores['date'] = pd.to_datetime(scores.date).astype(online.date.dtype)
        online = online.merge(scores, on=['date', 'asset'], how='left', validate='one_to_one')
    if tag == 'combo':
        added.update({f'g_{f}': f'B_ml v1 m0_static repair for {f}' for f in cfg.factors})
    online[list(added)] = online[list(added)].fillna(0.0)
    # environment() exposes exactly cfg.factors and cfg.features to the formulas.
    cfg = replace(cfg, features={**cfg.features, **added})
    policy = f'B_style_{tag}'
    formula = (lambda f: f'({f}) * (1 + {C} * g_style) * (1 + {C} * g_{f})') if tag == 'combo' else \
              (lambda f: f'({f}) * (1 + {C} * g_style)')
    quarters = sorted(online.date.dt.to_period('Q').astype(str).unique())
    decisions = pd.DataFrame([{'market': market, 'quarter': q, 'policy': policy, 'factor': f, 'candidate': 'learned',
                               'expression': formula(f)} for q in quarters for f in cfg.factors])
    decisions.to_csv(dest / 'decisions.csv', index=False)
    daily, factor_quarterly = continuous_accounts(online, cfg, directions, decisions, market, ['original', policy])
    daily['quarter'] = pd.to_datetime(daily.date).dt.to_period('Q').astype(str)
    daily.to_csv(dest / 'daily.csv', index=False)
    factor_quarterly.to_csv(dest / 'factor_quarterly.csv', index=False)
    performance = pd.DataFrame([{'market': market, 'policy': p, **account_performance(part.sort_values('date'))}
                                for p, part in daily.groupby('policy')])
    performance.to_csv(dest / 'performance.csv', index=False)
    q = daily.groupby(['market', 'policy', 'quarter'], as_index=False).agg(return_=('net_return', compound))
    original = q[q.policy == 'original'][['quarter', 'return_']].rename(columns={'return_': 'original_return'})
    q = q.merge(original, on='quarter')
    q['gain'] = q.return_ - q.original_return
    q['partial_quarter'] = q.quarter.isin(['2026Q2'] + (['2020Q3'] if market == 'star50' else []))
    q.to_csv(dest / 'quarterly.csv', index=False)
    save_json(dest / 'protocol.json', {'status': 'completed', 'input_fingerprint': key, 'market': market,
        'tag': tag, 'style_model': style_model(tag), 'policy': policy, 'c': C, 'formula': formula('F'),
        'config': asdict(cfg)})
    print(performance[['market', 'policy', 'net_total_return', 'annual_return', 'sharpe', 'max_drawdown']]
          .to_string(index=False), flush=True)


def report(plan, tags):
    """Per market: paired quarterly gain over B (full quarters), gain over A, final returns."""
    base_q = pd.read_csv(ROOT / 'runs/unified_six_markets/quarterly.csv')
    base_q = base_q[base_q.policy == 'market_state'].set_index(['market', 'quarter']).gain
    base_d = pd.read_csv(ROOT / 'runs/unified_six_markets/daily.csv')
    final = lambda d, m, p: (1 + d[(d.market == m) & (d.policy == p)].sort_values('date').net_return).prod() - 1
    t = lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    rows = []
    for tag in tags:
        out, policy = OUT / f'replay_{tag}', f'B_style_{tag}'
        q = pd.read_csv(out / 'quarterly.csv')
        q = q[(q.policy == policy) & ~q.partial_quarter].set_index(['market', 'quarter']).gain
        d = pd.read_csv(out / 'daily.csv')
        diffs = (q - base_q).dropna()
        for market in [m for m in plan['markets'] if m in diffs.index.get_level_values(0)]:
            x = diffs.loc[market]
            a, b, s = final(base_d, market, 'original'), final(base_d, market, 'market_state'), final(d, market, policy)
            rows.append({'tag': tag, 'market': market, 'quarters': len(x), 'mean_vs_B_pp': x.mean() * 100,
                         't_vs_B': t(x), 'mean_vs_A_pp': q.loc[market].mean() * 100, 't_vs_A': t(q.loc[market]),
                         'final_A_%': a * 100, 'final_B_%': b * 100, 'final_B_style_%': s * 100,
                         'B_style_minus_B_pp': (s - b) * 100})
        rows.append({'tag': tag, 'market': 'ALL', 'quarters': len(diffs), 'mean_vs_B_pp': diffs.mean() * 100,
                     't_vs_B': t(diffs), 'mean_vs_A_pp': q.mean() * 100, 't_vs_A': t(q),
                     'markets_positive_vs_B': int((diffs.groupby(level=0).mean() > 0).sum())})
    table = pd.DataFrame(rows)
    results = HERE / 'results'
    results.mkdir(exist_ok=True)
    name = '+'.join(tags)
    table.to_csv(results / f'report_{name}.csv', index=False)
    pd.set_option('display.width', 220)
    print(table.round(2).to_string(index=False))
    subprocess.run([sys.executable, str(HERE / 'plot.py'), *tags, '--output', str(results / f'b_vs_b_style_{name}.png')],
                   check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', default='configs/unified_benchmark.json')
    p.add_argument('--tag', choices=['s0', 's1', 'combo'])
    p.add_argument('--markets', nargs='+')
    p.add_argument('--resume', action='store_true', help='skip markets whose inputs and code are unchanged')
    p.add_argument('--report', nargs='+', metavar='TAG', help='compare finished replays with B, then stop')
    args = p.parse_args()
    plan = json.loads((ROOT / args.plan).read_text())
    if args.report:
        report(plan, args.report)
        return
    output = OUT / f'replay_{args.tag}'
    for market in args.markets or list(plan['markets']):
        run_market(plan, market, args.tag, output, args.resume)
    completed = [m for m in plan['markets'] if (output / m / 'protocol.json').exists()]
    for name in ['performance', 'quarterly', 'daily', 'factor_quarterly']:
        pd.concat([pd.read_csv(output / m / f'{name}.csv') for m in completed],
                  ignore_index=True).to_csv(output / f'{name}.csv', index=False)
    save_json(output / 'manifest.json', {'policy': f'B_style_{args.tag}', 'params': {'c': C},
        'requested_markets': list(plan['markets']), 'completed_markets': completed,
        'missing_markets': sorted(set(plan['markets']) - set(completed)),
        'status': 'all_replays_finished' if len(completed) == len(plan['markets']) else 'partial'})


if __name__ == '__main__':
    main()
