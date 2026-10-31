"""Three fixed configurations; continuous causal 2022--2023 economic selection."""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import dataclasses
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from factor_repair.data_provider import DataProvider, ResearchData
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals
from factor_repair.methods import profit_nonlinear_recovery as method

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/profit_nonlinear_recovery'
CONFIGS = [dict(name='identity', alpha=0.), dict(name='gate035', alpha=.35), dict(name='gate070', alpha=.70)]

def subset(data, mask, execution_settings, cutoff):
    observations = data.observations.loc[mask].reset_index(drop=True)
    keys = observations[['date', 'asset']]
    outcomes = keys.merge(data.outcomes, on=['date', 'asset'], validate='one_to_one')
    outcomes = outcomes[(outcomes.date < cutoff) & (outcomes.label_end < cutoff)].reset_index(drop=True)
    execution = keys.merge(data.execution, on=['date', 'asset'], validate='one_to_one')
    return ResearchData(data.market, observations, outcomes, execution, data.factors,
        data.features, dict(data.provenance, actual_start=str(observations.date.min().date()),
            actual_end=str(observations.date.max().date()), rows=len(observations),
            execution_settings=dataclasses.asdict(execution_settings)))

def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    provider = DataProvider(ROOT)
    data = provider.load('nasdaq100', start='2019-01-01', end='2023-12-31')
    factors = list(data.factors)
    assert len(factors) == 41
    directions = json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    directions = {f: directions[f] for f in factors}
    settings = ExecutionSettings.from_plan(provider.plan, 'nasdaq100')
    outputs = {c['name']: [] for c in CONFIGS}
    audits = []
    for origin in pd.date_range('2022-01-01', '2023-10-01', freq='QS'):
        history = subset(data, data.observations.date < origin, settings, origin)
        assert (history.observations.date < origin).all()
        assert (history.outcomes.label_end < origin).all()
        quarter_end = origin+pd.offsets.QuarterEnd()
        quarter = data.observations.loc[(data.observations.date >= origin) &
            (data.observations.date <= quarter_end)].reset_index(drop=True)
        model = method.fit(history, cutoff=origin, factors=factors, directions=directions,
            params=dict(alpha=.35), output=OUT/'checkpoints'/str(origin.date()), seed=7)
        for config in CONFIGS:
            model.settings['alpha'] = config['alpha']
            prediction = method.predict(model, quarter, factors=factors, directions=directions)
            a = quarter[factors].mul(pd.Series(directions)).to_numpy()
            correction = prediction[factors].to_numpy()-a
            assert np.max(np.abs(correction)) <= config['alpha']+1e-9
            assert prediction[['date', 'asset']].equals(quarter[['date', 'asset']])
            outputs[config['name']].append(prediction)
        audits.append(dict(origin=str(origin.date()), observations_end=str(history.observations.date.max().date()),
            fit_end=model.settings['training_end'], max_label_end=model.settings['max_label_end'],
            rows=model.settings['rows_used'], prediction_rows=len(quarter),
            max_correction=float(np.max(np.abs(correction)))))
        print(json.dumps(dict(origin=str(origin.date()), elapsed_seconds=round(time.time()-started, 2))), flush=True)
    signals = {name: pd.concat(parts, ignore_index=True) for name, parts in outputs.items()}
    settled = (data.outcomes.label_end < pd.Timestamp('2024-01-01')).groupby(data.outcomes.date).all()
    settled_dates = settled[settled].index
    eval_mask = ((data.execution.date >= pd.Timestamp('2022-01-01')) &
                 data.execution.date.isin(settled_dates))
    signals = {name: table[table.date.isin(settled_dates)].reset_index(drop=True)
               for name, table in signals.items()}
    evaluation = evaluate_signals(data.execution.loc[eval_mask].reset_index(drop=True), signals, settings,
        prediction_diagnostics=False, include_signal_accounts=True)
    evaluation.performance.to_csv(OUT/'development_performance.csv', index=False)
    evaluation.daily.to_csv(OUT/'development_daily.csv', index=False)
    evaluation.signal_performance.to_csv(OUT/'development_factor_performance.csv', index=False)
    selected = evaluation.performance.sort_values('net_total_return', ascending=False).iloc[0].method
    frozen = dict(selected=selected, params=dict(method.DEFAULTS, **next(
        {k:v for k,v in c.items() if k != 'name'} for c in CONFIGS if c['name']==selected)),
        configurations=CONFIGS, factors=factors, directions=directions, execution=dataclasses.asdict(settings),
        outer_selection='maximum common-evaluator net compounded return over eight stitched quarterly predictions',
        development_period=['2022-01-01', '2023-12-31'], origins=audits,
        settlement='entire dates require every label_end < 2024-01-01',
        total_seconds=time.time()-started, evaluation_protocol=evaluation.protocol,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            ROOT/'src/factor_repair/methods/profit_nonlinear_recovery.py', Path(__file__),
            ROOT/'tests/test_profit_nonlinear_recovery.py']})
    (OUT/'frozen_params.json').write_text(json.dumps(frozen, indent=2)+'\n')
    # Only after freezing selection: deterministic replay of chosen stitched scores.
    replay = evaluate_signals(data.execution.loc[eval_mask].reset_index(drop=True),
        {selected: signals[selected]}, settings, prediction_diagnostics=False)
    replay.performance.to_csv(OUT/'frozen_replay_performance.csv', index=False)
    replay.daily.to_csv(OUT/'frozen_replay_daily.csv', index=False)
    chosen = evaluation.performance.set_index('method').loc[selected, 'net_total_return']
    assert abs(chosen-replay.performance.iloc[0].net_total_return) < 1e-12
    print(evaluation.performance[['method', 'net_total_return', 'sharpe', 'turnover']].to_string(index=False), flush=True)
    print('Frozen: '+selected, flush=True)

if __name__ == '__main__':
    main()
