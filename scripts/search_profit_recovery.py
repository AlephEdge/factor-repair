#!/usr/bin/env python3
"""Bounded pre-2024 economic selection of factor recovery hyperparameters."""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
from factor_repair.data_provider import DataProvider
from factor_repair.methods import profit_recovery
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals
from factor_repair.evaluation import portfolio_metrics

# The first seven candidates form the initial search. Three economic gates were
# added in an explicitly recorded extension after observing weak, concentrated
# development gains. The selected parameters are frozen before final replay.
CANDIDATES = {
    'identity': {'noise_sigma': 0., 'persistence': 0.},
    'temporal_mild': {'noise_sigma': 0., 'persistence': .35},
    'temporal_strong': {'noise_sigma': 0., 'persistence': .65},
    'joint_mild': {'noise_sigma': .1, 'persistence': 0.},
    'joint_strong': {'noise_sigma': .3, 'persistence': 0.},
    'joint_temporal_mild': {'noise_sigma': .1, 'persistence': .35},
    'joint_temporal_strong': {'noise_sigma': .3, 'persistence': .35},
    'economic_scalar': {'noise_sigma': .1, 'persistence': 0., 'economic_mode': 'scalar'},
    'economic_auxiliary_gate': {'noise_sigma': .1, 'persistence': 0., 'economic_mode': 'auxiliary_gate'},
    'economic_factor_bins': {'noise_sigma': .1, 'persistence': 0., 'economic_mode': 'factor_bins'},
}
ORIGINS = pd.date_range('2022-01-01', '2023-10-01', freq='QS')
SOURCE_FILES = [
    'src/factor_repair/methods/profit_recovery.py',
    'scripts/search_profit_recovery.py',
    'src/factor_repair/data_provider.py',
    'src/factor_repair/signal_evaluation.py',
    'src/factor_repair/execution.py', 'src/factor_repair/evaluation.py',
    'configs/unified_benchmark.json', 'configs/factor_repair_us.json',
    'runs/unified_six_markets/factor_directions.json',
]


def hashes():
    return {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
            for path in SOURCE_FILES}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False)+'\n')


def run(output, *, seed=7):
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provider = DataProvider(ROOT)
    # There is intentionally no override for development end: this executable
    # cannot read a 2024+ panel or inspect final replay performance.
    data = provider.load('nasdaq100', start='2019-01-01', end='2023-12-31')
    factors = list(data.factors)
    if len(factors) != 41:
        raise ValueError('The experiment requires all 41 public factors')
    directions = json.loads((ROOT/SOURCE_FILES[-1]).read_text())['directions']
    source_hashes = hashes()
    fingerprint = hashlib.sha256(json.dumps(dict(
        sources=source_hashes, provenance=data.provenance,
        candidates=CANDIDATES, seed=seed, origins=[str(x.date()) for x in ORIGINS]),
        sort_keys=True).encode()).hexdigest()
    cache = output/'cache'/fingerprint[:16]
    cache.mkdir(parents=True, exist_ok=True)
    observations = data.observations
    validation_mask = observations.date.ge('2022-01-01')
    original = data.original_signals(factors, directions).loc[validation_mask].reset_index(drop=True)
    signals = {'identity': original}
    records = []
    fit_count = 0
    for name, params in CANDIDATES.items():
        if name == 'identity':
            continue
        pieces = []
        for origin in ORIGINS:
            end = origin+pd.DateOffset(months=3)
            fold = observations.loc[observations.date.ge(origin) & observations.date.lt(end)]
            folder = cache/name/str(origin.date())
            prediction_file = folder/'predictions.parquet'
            cached = prediction_file.exists() and (folder/'settings.json').exists()
            if cached:
                model = profit_recovery.load(folder)
                prediction = pd.read_parquet(prediction_file)
            else:
                model = profit_recovery.fit(data, factors=factors, directions=directions,
                    cutoff=origin, params=params, output=folder, seed=seed)
                fit_count += 1
                prediction = profit_recovery.predict(model, fold, factors=factors,
                    directions=directions, history=observations.loc[observations.date.lt(origin)])
                prediction.to_parquet(prediction_file, index=False)
            pieces.append(prediction)
            records.append(dict(candidate=name, origin=str(origin.date()),
                validation_start=str(fold.date.min().date()),
                validation_end=str(fold.date.max().date()),
                training_start=model.settings['training_start'],
                training_end=model.settings['training_end'],
                latest_label_end=model.settings['latest_label_end'],
                training_rows=model.settings['training_rows'], cached=cached))
        signals[name] = pd.concat(pieces, ignore_index=True)
        signals[name].to_parquet(cache/name/'stitched_predictions.parquet', index=False)
        print(json.dumps(dict(event='candidate_predictions_ready', candidate=name,
                              elapsed_seconds=round(time.monotonic()-started, 2))), flush=True)
    dates = original.date.unique()
    execution = data.execution.loc[data.execution.date.isin(dates)].reset_index(drop=True)
    outcomes = data.outcomes.loc[data.outcomes.date.isin(dates)].reset_index(drop=True)
    settings = ExecutionSettings.from_plan(provider.plan, 'nasdaq100')
    evaluation = evaluate_signals(execution, signals, settings, outcomes=outcomes,
        settled_through='2023-12-31', prediction_diagnostics=False, include_signal_accounts=True)
    performance = evaluation.performance.sort_values('net_total_return', ascending=False)
    performance['search_phase'] = np.where(performance.method.str.startswith('economic_'),
                                           'economic_extension', 'initial_seven')
    performance.to_csv(output/'candidate_performance.csv', index=False)
    evaluation.daily.to_csv(output/'candidate_daily.csv', index=False)
    evaluation.signal_performance.to_csv(output/'factor_performance.csv', index=False)
    pd.DataFrame(records).to_csv(output/'rolling_fit_audit.csv', index=False)
    # Quarter slices preserve the already executed continuous account path.
    quarters = []
    for (name, quarter), path in evaluation.daily.groupby(
            ['method', evaluation.daily.date.dt.to_period('Q')], sort=True):
        quarters.append(dict(candidate=name, quarter=str(quarter),
                             **portfolio_metrics(path.set_index('date'), settings)))
    pd.DataFrame(quarters).to_csv(output/'quarterly_performance.csv', index=False)
    selected_name = str(performance.iloc[0].method)
    selected_params = dict(profit_recovery.DEFAULT_PARAMS)
    selected_params.update(CANDIDATES[selected_name])
    original_return = float(performance.loc[performance.method.eq('identity'), 'net_total_return'].iloc[0])
    selected_return = float(performance.iloc[0].net_total_return)
    quarter_table = pd.DataFrame(quarters).pivot(index='quarter', columns='candidate',
                                                values='net_total_return')
    factor_table = evaluation.signal_performance.pivot(index='signal', columns='method',
                                                       values='net_total_return')
    quarter_gain = quarter_table[selected_name]-quarter_table['identity']
    factor_gain = factor_table[selected_name]-factor_table['identity']
    diagnostics = dict(
        selected_candidate=selected_name,
        selected_quarter_wins=int((quarter_gain > 0).sum()), quarters=len(quarter_gain),
        selected_factor_wins=int((factor_gain > 0).sum()), factors=len(factor_gain),
        median_factor_return_gain=float(factor_gain.median()),
        minimum_quarter_return_gain=float(quarter_gain.min()),
        maximum_quarter_return_gain=float(quarter_gain.max()),
        interpretation='Aggregate account improvement need not imply broad factor-wise dominance; all negative settings are retained.',
        diagnostic_only=True)
    write_json(output/'development_diagnostics.json', diagnostics)
    selected_model = profit_recovery.fit(data, factors=factors, directions=directions,
        cutoff='2024-01-01', params=selected_params, output=output/'selected_model', seed=seed)
    fit_count += 1
    write_json(output/'source_hashes.json', source_hashes)
    selection = dict(
        method='profit_selected_factor_recovery', selected_candidate=selected_name,
        parameters=selected_params, selected_net_total_return=selected_return,
        original_net_total_return=original_return,
        net_total_return_gain=selected_return-original_return,
        search_candidates=CANDIDATES, candidate_count=len(CANDIDATES),
        search_phases=[dict(name='initial_seven', candidates=list(CANDIDATES)[:7],
            preserved_evidence='phase_one/', selected_candidate='joint_mild'),
            dict(name='economic_extension', candidates=list(CANDIDATES)[7:],
                 reason='Initial net gain was small and only16/41 sleeves improved; test factor-specific return-guided reconstruction correction gates.')],
        newly_executed_fits=fit_count, chronological_origins=[str(x.date()) for x in ORIGINS],
        development_start='2019-01-01', development_end='2023-12-31',
        selection_start='2022-01-01', selection_end=evaluation.protocol['end'],
        fit_market='nasdaq100', factors=factors, directions=directions,
        objective='maximum net compounded return of continuous stitched out-of-sample daily returns across all 41 factor accounts',
        evaluator_protocol=evaluation.protocol, source_hashes=source_hashes,
        input_provenance=data.provenance, fingerprint=fingerprint,
        development_diagnostics=diagnostics,
        elapsed_seconds=time.monotonic()-started,
        final_fit=selected_model.settings,
        final_replay_protocol='fixed selected parameters; local-market quarterly refits from strictly earlier settled observations; no final replay outcomes used in this search',
        limitations=['Settings selected on only one development market and two out-of-sample years.',
                    'Recovery references observed factors, not an identifiable latent financial truth.',
                    'Temporal filtering changes measurement horizon; exact one-day measurement reconstruction is no longer the sole objective.',
                    'Final replay is a transfer/replay evaluation, not untouched confirmation.'])
    write_json(output/'selection.json', selection)
    print(performance[['method', 'net_total_return', 'sharpe', 'turnover']].to_string(index=False), flush=True)
    print(json.dumps(dict(event='complete', selected=selected_name, parameters=selected_params,
        net_gain=selected_return-original_return, output=str(output.resolve()),
        elapsed_seconds=round(time.monotonic()-started, 2))), flush=True)
    return selection


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'runs/profit_recovery')
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    run(args.output, seed=args.seed)
