#!/usr/bin/env python3
"""Fixed three-amplitude development replay; reads no post-2023 panels."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from factor_repair.data_provider import DataProvider
from factor_repair.methods import profit_scaled_decision as method
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals


def main():
    started=time.monotonic()
    root=Path(__file__).resolve().parents[1]
    dest=root/'runs/profit_scaled_decision'; dest.mkdir(parents=True,exist_ok=True)
    provider=DataProvider(root)
    data=provider.load('nasdaq100',start='2019-01-01',end='2023-12-31')
    factors=list(data.factors)
    assert len(factors)==41
    directions=json.loads((root/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    settings=ExecutionSettings.from_plan(provider.plan,'nasdaq100')
    data.provenance['execution_settings']=asdict(settings)
    mask=data.execution.date.between('2022-01-01','2023-12-31')
    execution=data.execution.loc[mask].reset_index(drop=True)
    identity=data.original_signals(factors,directions)
    identity=identity[identity.date.between('2022-01-01','2023-12-31')].reset_index(drop=True)
    parity=[]
    # One real local execution with locked rows, and all fields of the common evaluator.
    recent=method.settled_history(data,'2022-01-01')
    theta=method.coefficient_candidates()[1]
    scale=max(float(np.std(recent.observations.loc[recent.observations.eligible,'regime'])),1e-6)
    table=method._score(recent.observations,factors,directions,theta,scale,.25)
    expected=evaluate_signals(recent.execution,{'candidate':table},settings,prediction_diagnostics=False).daily
    actual=method.exact_daily(recent.execution,table[factors].to_numpy(float).T,settings)
    for field in method.FIELDS:
        error=float(np.max(np.abs(expected[field].to_numpy()-actual[field].to_numpy())))
        parity.append(dict(field=field,max_absolute_error=error))
        np.testing.assert_allclose(actual[field],expected[field],atol=2e-14,rtol=2e-13)
    (dest/'parity.json').write_text(json.dumps(dict(fields=parity,
        real_blocked_sell_rows=int((~recent.execution.can_sell).sum()),
        real_blocked_buy_rows=int((~recent.execution.can_buy).sum()),quarter_continuity=True),indent=2)+'\n')
    signals={'identity':identity}
    for amplitude in method.AMPLITUDES:
        name='amplitude_'+str(amplitude).replace('.','p')
        pieces=[]
        for quarter in pd.period_range('2022Q1','2023Q4',freq='Q'):
            local=dest/name/str(quarter)
            model=method.fit(data,cutoff=quarter.start_time,factors=factors,directions=directions,
                params={'amplitude':amplitude},output=local)
            obs=data.observations[data.observations.date.dt.to_period('Q')==quarter]
            pieces.append(method.predict(model,obs,factors=factors,directions=directions))
            print(name,str(quarter),'selected',model['selected'],'seconds',round(time.monotonic()-started,1),flush=True)
        signals[name]=pd.concat(pieces,ignore_index=True)
    outcomes=data.outcomes[data.outcomes.date.between('2022-01-01','2023-12-31')].reset_index(drop=True)
    evaluation=evaluate_signals(execution,signals,settings,outcomes=outcomes,
        settled_through=pd.Timestamp('2024-01-01')-pd.Timedelta(nanoseconds=1),
        prediction_diagnostics=False)
    evaluation.daily.to_csv(dest/'development_daily.csv.gz',index=False,compression='gzip')
    evaluation.performance.to_csv(dest/'development_performance.csv',index=False)
    totals=dict(zip(evaluation.performance.method,
        evaluation.performance.net_total_return.astype(float)))
    winner=max([name for name in totals if name!='identity'],key=lambda name:totals[name])
    amplitude=float(winner.removeprefix('amplitude_').replace('p','.'))
    sources=['src/factor_repair/methods/profit_scaled_decision.py','scripts/search_profit_scaled_decision.py',
             'src/factor_repair/execution.py','src/factor_repair/signal_evaluation.py',
             'src/factor_repair/data_provider.py','runs/unified_six_markets/factor_directions.json',
             'tests/test_profit_scaled_decision.py']
    freeze=dict(selected_params={'amplitude':amplitude},selection='maximum continuous 2022–2023 net compounded return',
        outer_settings=3,origins=8,candidates_per_origin=17,seed=7,net_total_returns=totals,
        original_factor_coefficient=1,coefficient_slots=6,max_nonzero_coefficients=6,
        factor_accounts=41,lookback_quarters=2,terms=['l','v','A*l','A*v','A*q','l*v'],
        execution=asdict(settings),development_market='nasdaq100',development_panel_end='2023-12-31',
        prediction_inputs=['own oriented factor A','liquidity','volatility','regime'],
        seconds=time.monotonic()-started,data_provenance=data.provenance,
        evaluation_protocol=evaluation.protocol,
        source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources})
    (dest/'frozen.json').write_text(json.dumps(freeze,indent=2)+'\n')
    print(json.dumps(dict(selected=amplitude,returns=totals,seconds=freeze['seconds'])),flush=True)

if __name__=='__main__': main()
