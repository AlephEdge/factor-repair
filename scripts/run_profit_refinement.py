#!/usr/bin/env python3
"""Replay independently developed profit variants with one common evaluator.

Candidate settings are frozen from pre-2024 chronological development. Each
quarter's fitted parameters use only its local, strictly earlier history.
No setting is picked using final-market performance or permutation diagnostics.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import argparse
from dataclasses import asdict
import hashlib
from importlib import import_module
import json
from pathlib import Path
import pickle
import sys
import time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from factor_repair.data_provider import DataProvider,file_record
from factor_repair.method_comparison import subset,native_signals,permuted_observations
from factor_repair.signal_evaluation import ExecutionSettings,evaluate_signals
from scripts.run_coarse_tuning import save,signature,valid_data

METHODS={
 'payoff_calibration':('factor_repair.methods.profit_payoff','runs/profit_payoff/selected.json'),
 'measurement_recovery':('factor_repair.methods.profit_recovery','runs/profit_recovery/selection.json'),
 'learned_repair':('factor_repair.methods.profit_learned','runs/profit_learned/selection.json'),
 'decision_focused':('factor_repair.methods.profit_decision','runs/profit_decision/development/selected_config.json')}


def selection_for(method):
    module_name,path=METHODS[method];record=json.loads((ROOT/path).read_text())
    if method=='learned_repair':params=record['selected']['params']
    elif method=='decision_focused':params=record.get('parameters',record.get('params',record.get('selected',{})))
    else:params=record['parameters']
    return import_module(module_name),params,record,file_record(ROOT/path,ROOT)


def replay(method,market,provider,output):
    module,params,selection,selection_file=selection_for(method)
    folder=output/'markets'/market/method;folder.mkdir(parents=True,exist_ok=True)
    history=provider.load(market,start='2019-01-01',end='2026-05-31')
    settings=ExecutionSettings.from_plan(provider.plan,market)
    history.provenance['execution_settings']=asdict(settings)
    factors=list(provider.factors);directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    data=valid_data(history,['2024-01-01','2026-05-31'])
    sources=[file_record(Path(module.__file__),ROOT),file_record(Path(__file__),ROOT),
        *[file_record(ROOT/path,ROOT) for path in ['src/factor_repair/execution.py',
        'src/factor_repair/signal_evaluation.py','src/factor_repair/data_provider.py',
        'src/factor_repair/method_comparison.py','src/factor_repair/evaluation.py',
        'src/factor_repair/methods/refined_learned_repair.py',
        'src/factor_repair/methods/exploratory_c.py',
        'src/factor_repair/methods/decision_focused.py','scripts/run_coarse_tuning.py']]]
    inputs=dict(method=method,market=market,parameters=params,selection=selection_file,sources=sources,
        data=history.provenance,execution=asdict(settings),directions=directions,
        direction_source=file_record(ROOT/'runs/unified_six_markets/factor_directions.json',ROOT),seed=7,permutation_seed=0,
        test=['2024-01-01','2026-05-31'],refit_months=3)
    fingerprint=signature(inputs);done=folder/'protocol.json'
    if done.exists():
        old=json.loads(done.read_text())
        if old.get('complete') and old['fingerprint']==fingerprint and all(
            (folder/name).exists() and file_record(folder/name,ROOT)['sha256']==digest for name,digest in old['files'].items()):
            print('Reuse',market,method,flush=True);return
    pieces=[];shuffled_pieces=[];fit_records=[];started=time.monotonic()
    for quarter in pd.period_range('2024Q1','2026Q2',freq='Q'):
        cutoff=quarter.start_time
        frame=data.observations[data.observations.date.between(cutoff,quarter.end_time)].reset_index(drop=True)
        if frame.empty:continue
        # Fitting never even receives observations dated at/after the decision.
        past=subset(history,history.observations.date.min(),cutoff-pd.Timedelta(days=1))
        dest=folder/'fits'/str(quarter);dest.mkdir(parents=True,exist_ok=True)
        fit_key=signature(dict(fingerprint=fingerprint,cutoff=str(cutoff)))
        checkpoint=dest/'checkpoint.pkl';record_path=dest/'fit_record.json'
        reusable=False
        if checkpoint.exists() and record_path.exists():
            record=json.loads(record_path.read_text());reusable=(record['fingerprint']==fit_key and record['sha256']==file_record(checkpoint,ROOT)['sha256'])
        if reusable:
            with checkpoint.open('rb') as stream:model=pickle.load(stream)
        else:
            model=module.fit(past,cutoff=cutoff,factors=factors,directions=directions,params=params,output=dest,seed=7)
            with checkpoint.open('wb') as stream:pickle.dump(model,stream)
            save(record_path,dict(fingerprint=fit_key,sha256=file_record(checkpoint,ROOT)['sha256']))
        pieces.append(module.predict(model,frame,factors=factors,directions=directions,history=history))
        shuffled=permuted_observations(frame,factors,0)
        shuffled_pieces.append(module.predict(model,shuffled,factors=factors,directions=directions,history=history))
        fit_records.append(dict(quarter=str(quarter),cutoff=str(cutoff.date()),
            observations_max=str(past.observations.date.max().date()),parameters=params,
            checkpoint=file_record(checkpoint,ROOT)))
        print('Predict',market,method,str(quarter),'elapsed',round(time.monotonic()-started),flush=True)
    real=pd.concat(pieces,ignore_index=True);permuted=pd.concat(shuffled_pieces,ignore_index=True)
    if len(real)!=len(data.observations) or real.duplicated(['date','asset']).any():raise ValueError('Unpaired prediction rows')
    result=evaluate_signals(data.execution,{method:real,'permuted_'+method:permuted},settings,
        outcomes=data.outcomes,settled_through='2026-05-31',prediction_diagnostics=True)
    for name,table in [('daily',result.daily),('performance',result.performance),('prediction',result.prediction)]:table.to_csv(folder/f'{name}.csv',index=False)
    save(folder/'fits.json',fit_records)
    save(done,dict(complete=True,inputs=inputs,fingerprint=fingerprint,selection=selection,
        files={n:file_record(folder/n,ROOT)['sha256'] for n in ['daily.csv','performance.csv','prediction.csv','fits.json']}))
    print('COMPLETE',market,method,result.performance[['method','annual_return']].to_dict('records'),flush=True)


def summarize(output):
    provider=DataProvider(ROOT);old=pd.read_csv(ROOT/'results/method_performance.csv');daily_old=pd.read_csv(ROOT/'results/method_daily.csv')
    rows=[];daily=[];perf=[];predictions=[];available=[]
    for market in provider.plan['markets']:
        for method in METHODS:
            path=output/'markets'/market/method
            if not (path/'protocol.json').exists():continue
            p=pd.read_csv(path/'performance.csv');d=pd.read_csv(path/'daily.csv')
            p['market']=market;d['market']=market
            daily.append(d);perf.append(p);pr=pd.read_csv(path/'prediction.csv');pr['market']=market;predictions.append(pr)
            ref=old[(old.market==market)&(old.method==method)].iloc[0]
            native=old[(old.market==market)&(old.method=='original')].iloc[0]
            after=p[p.method==method].iloc[0]
            w=d.pivot(index='date',columns='method',values='net_return')
            b=daily_old[daily_old.market==market].pivot(index='date',columns='method',values='net_return').reindex(w.index)
            if b.isna().any().any():raise ValueError('Reference dates do not cover new replay')
            d1=25200*(w[method]-w['permuted_'+method]).mean();d0=25200*(b.original-b.permuted_original).mean()
            rows.append(dict(market=market,method=method,original_annual=100*native.annual_return,
                reference_annual=100*ref.annual_return,annual_return=100*after.annual_return,
                gain_over_original_pp=100*(after.annual_return-native.annual_return),
                gain_over_reference_pp=100*(after.annual_return-ref.annual_return),
                net_total_return=after.net_total_return,sharpe=after.sharpe,max_drawdown=after.max_drawdown,
                D1_pp=d1,D1_minus_D0_pp=d1-d0))
            available.append([market,method])
    if not rows:return
    table=pd.DataFrame(rows);table.to_csv(output/'comparison.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(output/'daily.csv',index=False)
    pd.concat(perf,ignore_index=True).to_csv(output/'performance.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(output/'prediction.csv',index=False)
    save(output/'protocol.json',dict(complete=len(available)==24,available=available,
        primary='net after-cost return; diagnostics never used for selection',
        development=['2022-01-01','2023-12-31'],test=['2024-01-01','2026-05-31'],
        refit='quarterly using local past; source hyperparameters frozen before test replay',
        historical_scope='2020--2023 retained separately;2024+ is development replay, not untouched confirmation',
        reference_sources=[file_record(ROOT/path,ROOT) for path in ['results/method_performance.csv','results/method_daily.csv']]))
    print(table.groupby('method')[['annual_return','gain_over_original_pp','gain_over_reference_pp','D1_pp']].mean().to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',choices=list(METHODS),default=list(METHODS))
    parser.add_argument('--markets',nargs='+')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/profit_refinement')
    parser.add_argument('--summarize-only',action='store_true');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.summarize_only:
        provider=DataProvider(ROOT)
        for market in args.markets or list(provider.plan['markets']):
            for method in args.methods:replay(method,market,provider,args.output)
    summarize(args.output)


if __name__=='__main__':main()
