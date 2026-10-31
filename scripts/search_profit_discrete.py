#!/usr/bin/env python3
"""Fixed three-way 2022--2023 causal development; never load later panels."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='2'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]
from dataclasses import asdict
import hashlib
import json
import pickle
import time
import numpy as np
import pandas as pd
from factor_repair.data_provider import DataProvider,file_record
from factor_repair.methods import profit_discrete as method
from factor_repair.signal_evaluation import ExecutionSettings,evaluate_signals


def save(path,value):
    path.write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+'\n')


def main():
    started=time.monotonic()
    output=ROOT/'runs/profit_discrete';output.mkdir(parents=True,exist_ok=True)
    provider=DataProvider(ROOT)
    history=provider.load('nasdaq100',start='2019-01-01',end='2023-12-31',features=['liquidity','volatility','regime'])
    factors=list(provider.factors)
    directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    settings=ExecutionSettings.from_plan(provider.plan,'nasdaq100')
    history.provenance['execution_settings']=asdict(settings)
    configurations=list(method.CONFIGURATIONS)
    sources=['src/factor_repair/methods/profit_discrete.py','scripts/search_profit_discrete.py',
        'src/factor_repair/methods/refined_learned_repair.py','src/factor_repair/data_provider.py',
        'src/factor_repair/signal_evaluation.py','src/factor_repair/execution.py','src/factor_repair/evaluation.py',
        'tests/test_profit_discrete.py']
    source_hashes={p:file_record(ROOT/p,ROOT)['sha256'] for p in sources}
    protocol=dict(method='factor_repair.methods.profit_discrete',configurations=configurations,
        factors=factors,directions=directions,origin_periods=['2022Q1','2022Q2','2022Q3','2022Q4','2023Q1','2023Q2','2023Q3','2023Q4'],
        development_start='2022-01-01',development_end='2023-12-31',data_start='2019-01-01',data_end='2023-12-31',
        basis=list(method.BASIS),execution=asdict(settings),seed=7,cpu_threads=2,
        objective='maximum combined 2022-2023 compounded net return; identity wins exact ties',
        inner_objective='per-factor historical compounded exact net wealth over fixed support window',
        execution_context='each finite library account starts in 2019 and carries cash/holdings across historical dates',
        library='identity and x +/- amplitude times each of the other eight frozen coordinates; x coefficient is always +1',
        capacity=dict(coefficients_per_factor=9,nonzero_max=2,fitted_continuous_parameters=0,library_points=17),
        source_hashes=source_hashes,data=history.provenance)
    save(output/'protocol.json',protocol)
    settled_dates,_=method._settled(history,'2024-01-01')
    dates=settled_dates[settled_dates>=pd.Timestamp('2022-01-01')]
    execution=history.execution.loc[history.execution.date.isin(dates)].copy()
    signals={};records=[];models={}
    # Decisions are chronological. Cache extension only inspects fully settled prefixes.
    signal_parts={str(i):[] for i in range(len(configurations))}
    for quarter in pd.period_range('2022Q1','2023Q4',freq='Q'):
        observations=history.observations.loc[history.observations.date.isin(dates)&
            (history.observations.date.dt.to_period('Q')==quarter)].copy()
        for i,params in enumerate(configurations):
            folder=output/f'candidate_{i}'/str(quarter)
            model=method.fit(history,cutoff=quarter.start_time,factors=factors,directions=directions,params=params,output=folder,seed=7)
            signal_parts[str(i)].append(method.predict(model,observations,factors=factors,directions=directions))
            models[(i,str(quarter))]=model
            records.append(dict(candidate=i,quarter=str(quarter),**model['record']))
        print(f'{quarter} complete, {time.monotonic()-started:.2f}s',flush=True)
        if time.monotonic()-started>420:
            raise RuntimeError('Fixed 8-minute development budget nearly exhausted; stop without extra search')
    for i in range(len(configurations)):
        signals['candidate_'+str(i)]=pd.concat(signal_parts[str(i)],ignore_index=True)
    # Single unchanged evaluator call, combining all eight quarter signals.
    result=evaluate_signals(execution,signals,settings,prediction_diagnostics=False)
    summary=result.performance.copy()
    summary['candidate']=summary.method.str.removeprefix('candidate_').astype(int)
    winner=int(summary.net_total_return.to_numpy(float).argmax())
    summary['selected']=np.arange(len(summary))==winner
    summary.to_csv(output/'development_metrics.csv',index=False)
    result.daily.to_csv(output/'development_daily.csv',index=False)
    save(output/'causal_records.json',records)
    selected=dict(method='factor_repair.methods.profit_discrete',parameters=configurations[winner],
        selected_name='candidate_'+str(winner),selected_candidate=winner,
        development_metric=summary.iloc[winner].to_dict(),identity_metric=summary.iloc[0].to_dict(),
        source_hashes=source_hashes,capacity=protocol['capacity'],elapsed_seconds=time.monotonic()-started,
        causal_checks=dict(origins=8,strict_settlement=all(r['strictly_settled'] for r in records),
        observed_date_max=str(history.observations.date.max()),loaded_years=[2019,2020,2021,2022,2023]),
        selected_model_paths=[f'runs/profit_discrete/candidate_{winner}/{q}/model.pkl' for q in pd.period_range('2022Q1','2023Q4',freq='Q')])
    save(output/'selection.json',selected)
    print(summary[['candidate','net_total_return','net_excess_total_return','annual_return','max_drawdown','selected']].to_string(index=False),flush=True)
    print(json.dumps(dict(selected=winner,parameters=configurations[winner],seconds=time.monotonic()-started)),flush=True)


if __name__=='__main__':main()
