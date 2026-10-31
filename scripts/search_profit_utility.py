#!/usr/bin/env python3
"""Bounded Nasdaq100 2019--2023 profit-utility development search only."""
from __future__ import annotations

import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '2'

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from factor_repair.data_provider import DataProvider, file_record
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals
from factor_repair.methods import profit_utility as method


def grid():
    return [dict(lookback_days=days, temperature=.25, anchor_penalty=penalty,
                 max_iter=40) for days in [252, 504] for penalty in [.001, .01]]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    provider = DataProvider(ROOT)
    factors = list(provider.factors)
    if len(factors) != 41:
        raise ValueError('This fixed development search requires all 41 factors')
    direction_path = ROOT/'runs/unified_six_markets/factor_directions.json'
    directions = json.loads(direction_path.read_text())['directions']
    settings = ExecutionSettings.from_plan(provider.plan, 'nasdaq100')
    data = provider.load('nasdaq100', start='2019-01-01', end='2023-12-31')
    names = ['src/factor_repair/methods/profit_utility.py', 'scripts/search_profit_utility.py',
             'tests/test_profit_utility.py', 'src/factor_repair/data_provider.py',
             'src/factor_repair/signal_evaluation.py', 'src/factor_repair/execution.py',
             'src/factor_repair/evaluation.py', 'configs/unified_benchmark.json',
             'runs/unified_six_markets/factor_directions.json']
    sources = [file_record(ROOT/name, ROOT) for name in names]
    protocol = dict(complete=False, method='profit_utility', market='nasdaq100',
        history=['2019-01-01', '2023-12-31'], validation=['2022-01-01', '2023-12-31'],
        quarterly_origins=[str(q) for q in pd.period_range('2022Q1', '2023Q4', freq='Q')],
        selection='maximum continuously compounded common after-cost 2022--2023 net total return',
        candidate_grid=grid(), factors=factors, directions=directions, sources=sources,
        execution=asdict(settings), threads=2, seed=7, data=data.provenance,
        constraints='same nine basis coordinates and inputs; nine coefficients per factor; no 2024+ performance read',
        training='strictly settled complete eligible historical days; freeze model within each quarter',
        surrogate_limitations='soft allocations and target-weight turnover approximate common top-k/drop execution')
    save(output/'protocol.json', protocol)
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    mask = data.observations.date.between('2022-01-01', '2023-12-31')
    observations = data.observations.loc[mask].reset_index(drop=True)
    execution = data.execution.loc[data.execution.date.between('2022-01-01', '2023-12-31')].reset_index(drop=True)
    outcomes = data.outcomes.loc[data.outcomes.date.between('2022-01-01', '2023-12-31')].reset_index(drop=True)
    identity = observations[['date', 'asset']+factors].copy()
    identity[factors] = identity[factors]*np.array([directions[f] for f in factors])
    evaluation_kwargs = dict(outcomes=outcomes, settled_through='2023-12-31', prediction_diagnostics=False)
    baseline = evaluate_signals(execution, {'identity': identity}, settings, **evaluation_kwargs)
    baseline.daily.to_csv(output/'identity_daily.csv', index=False)
    baseline.performance.to_csv(output/'identity_performance.csv', index=False)
    rows = []
    quarters = observations.date.dt.to_period('Q')
    for i, base_params in enumerate(grid()):
        folder = output/f'candidate_{i}'
        folder.mkdir(exist_ok=True)
        params = dict(base_params, buy_cost_bps=settings.buy_cost_bps, sell_cost_bps=settings.sell_cost_bps)
        started = time.monotonic()
        predictions, quarter_records = [], []
        for quarter in pd.period_range('2022Q1', '2023Q4', freq='Q'):
            tick = time.monotonic()
            model = method.fit(data, cutoff=quarter.start_time, factors=factors,
                directions=directions, params=params, output=folder/str(quarter), seed=7)
            query = observations.loc[quarters == quarter].reset_index(drop=True)
            predictions.append(method.predict(model, query, factors=factors, directions=directions))
            quarter_records.append(dict(quarter=str(quarter), **model['protocol']))
            print(json.dumps(dict(candidate=i, quarter=str(quarter), seconds=round(time.monotonic()-tick, 2),
                train_days=model['protocol']['train_days'], iterations=model['protocol']['iterations'])), flush=True)
        stitched = pd.concat(predictions, ignore_index=True)
        measured = evaluate_signals(execution, {'profit_utility': stitched}, settings, **evaluation_kwargs)
        measured.daily.to_csv(folder/'daily.csv', index=False)
        measured.performance.to_csv(folder/'performance.csv', index=False)
        save(folder/'quarters.json', quarter_records)
        performance = measured.performance.iloc[0].to_dict()
        actual_total = float(np.prod(1+measured.daily.net_return.to_numpy())-1)
        row = dict(performance, candidate=i, params=params, net_total_return=actual_total,
            seconds=time.monotonic()-started)
        rows.append(row)
        save(output/'candidates.json', rows)
        pd.DataFrame([{k: v for k, v in r.items() if k != 'params'} for r in rows]).to_csv(output/'candidates.csv', index=False)
        print(json.dumps(dict(candidate=i, net_total_return=actual_total, seconds=row['seconds'])), flush=True)
    selected = max(rows, key=lambda r: r['net_total_return'])
    identity_total = float(np.prod(1+baseline.daily.net_return.to_numpy())-1)
    selection = dict(selected=selected, identity=dict(baseline.performance.iloc[0].to_dict(),
        net_total_return=identity_total), gain_pp=100*(selected['net_total_return']-identity_total),
        fingerprint=fingerprint, sources=sources, evaluator_protocol=baseline.protocol)
    save(output/'selection.json', selection)
    protocol.update(complete=True, selected_candidate=selected['candidate'], fingerprint=fingerprint)
    save(output/'protocol.json', protocol)
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/profit_utility')
    run(parser.parse_args().output)
