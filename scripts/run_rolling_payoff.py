#!/usr/bin/env python3
"""Recent-window fit/select, next-quarter deployment; no inner validation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='2'
import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from factor_repair.data_provider import DataProvider,ResearchData,file_record
from factor_repair.method_comparison import subset,native_signals
from factor_repair.signal_evaluation import ExecutionSettings,evaluate_signals
from factor_repair.methods import rolling_payoff as method


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+'\n');temp.replace(path)


def signature(value):return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()


def sources():
    return [file_record(ROOT/path,ROOT) for path in (
        'src/factor_repair/methods/rolling_payoff.py','src/factor_repair/methods/profit_payoff.py',
        'src/factor_repair/data_provider.py','src/factor_repair/signal_evaluation.py',
        'src/factor_repair/execution.py','src/factor_repair/evaluation.py',
        'src/factor_repair/method_comparison.py','configs/rolling_payoff.json')]


def run_market(provider,plan,output,market,directions):
    folder=output/market;folder.mkdir(parents=True,exist_ok=True)
    start=pd.Timestamp(plan['test'][0])-pd.DateOffset(months=max(plan['months']))
    history=provider.load(market,start=str(start.date()),end=plan['test'][1],features=[])
    settings=ExecutionSettings.from_plan(provider.plan,market)
    history.provenance['execution_settings']=asdict(settings)
    data=subset(history,*plan['test']);factors=list(data.factors)
    inputs=dict(plan=plan,data=history.provenance,sources=sources(),directions=directions,
                execution=asdict(settings),internal_validation=False,selection_is_in_sample=True)
    key=signature(inputs);done=folder/'protocol.json'
    if done.exists():
        old=json.loads(done.read_text())
        if old.get('complete') and old['fingerprint']==key and all(
            (folder/name).exists() and file_record(folder/name,ROOT)['sha256']==sha for name,sha in old['files'].items()):
            print('Reuse',market,flush=True);return
    pieces={f'recent_{months}m':[] for months in plan['months']};choices=[];audits=[]
    started=time.monotonic()
    for quarter in pd.period_range(*plan['test'],freq='Q'):
        cutoff=quarter.start_time
        frame=data.observations.loc[data.observations.date.between(cutoff,quarter.end_time)].reset_index(drop=True)
        if frame.empty:continue
        for months in plan['months']:
            fit_folder=folder/'fits'/str(quarter)/f'{months}m';fit_folder.mkdir(parents=True,exist_ok=True)
            cache=fit_folder/'checkpoint.pkl';record_path=fit_folder/'protocol.json'
            fit_key=signature(dict(inputs=key,quarter=str(quarter),months=months))
            reuse=False
            if cache.exists() and record_path.exists():
                record=json.loads(record_path.read_text());reuse=record['fingerprint']==fit_key and record['checkpoint']==file_record(cache,ROOT)['sha256']
            if reuse:
                with cache.open('rb') as stream:model=pickle.load(stream)
            else:
                begin=cutoff-pd.DateOffset(months=months)
                def recent(table):return table.loc[table.date.ge(begin)&table.date.lt(cutoff)].copy()
                past=ResearchData(market,recent(history.observations),recent(history.outcomes),
                    recent(history.execution),history.factors,{},history.provenance)
                model,selection=method.fit(past,cutoff=cutoff,factors=factors,directions=directions,months=months)
                selection.daily.to_parquet(fit_folder/'in_sample_daily.parquet',index=False)
                selection.signal_daily.to_parquet(fit_folder/'in_sample_factor_daily.parquet',index=False)
                selection.performance.to_csv(fit_folder/'in_sample_performance.csv',index=False)
                with cache.open('wb') as stream:pickle.dump(model,stream)
                save(record_path,dict(fingerprint=fit_key,checkpoint=file_record(cache,ROOT)['sha256'],selection=model.selection))
            pieces[f'recent_{months}m'].append(method.predict(model,frame,factors=factors,directions=directions))
            choices.extend([dict(market=market,quarter=str(quarter),months=months,**row) for row in model.selection['choices']])
            audits.append(dict(market=market,quarter=str(quarter),months=months,
                history_start=model.selection['history_start'],history_end=model.selection['history_end'],
                max_fitting_label_end=model.selection['max_fitting_label_end'],
                max_selection_label_end=model.selection['max_selection_label_end'],**model.selection['audit']))
            print(json.dumps(dict(event='quarter',market=market,quarter=str(quarter),months=months,
                modified_factors=model.selection['audit']['nonzero_factors'],seconds=round(time.monotonic()-started,1))),flush=True)
    signals={name:pd.concat(values,ignore_index=True) for name,values in pieces.items()}
    signals['original']=native_signals(data.observations,factors,directions)
    result=evaluate_signals(data.execution,signals,settings,outcomes=data.outcomes,
        settled_through=plan['test'][1],prediction_diagnostics=False,include_signal_accounts=True)
    files={}
    for name in ('daily','performance','signal_daily','signal_performance'):
        path=folder/(name+'.parquet');getattr(result,name).to_parquet(path,index=False)
        files[path.name]=file_record(path,ROOT)['sha256']
    pd.DataFrame(choices).to_csv(folder/'choices.csv',index=False)
    pd.DataFrame(audits).to_csv(folder/'fit_audit.csv',index=False)
    for name,signal in signals.items():
        if name!='original':
            path=folder/(name+'_signals.parquet');signal.to_parquet(path,index=False)
            files[path.name]=file_record(path,ROOT)['sha256']
    for name in ('choices.csv','fit_audit.csv'):files[name]=file_record(folder/name,ROOT)['sha256']
    save(done,dict(complete=True,fingerprint=key,inputs=inputs,files=files))
    print(json.dumps(dict(event='complete',market=market,performance=result.performance[['method','annual_return']].to_dict('records'))),flush=True)
    del history,data,result,signals;gc.collect()


def summarize(output):
    rows=[];audits=[]
    for folder in output.iterdir():
        if not folder.is_dir() or not (folder/'protocol.json').exists():continue
        protocol=json.loads((folder/'protocol.json').read_text())
        if not protocol.get('complete'):continue
        rows.append(pd.read_parquet(folder/'performance.parquet').assign(market=folder.name))
        audits.append(pd.read_csv(folder/'fit_audit.csv'))
    if not rows:return
    table=pd.concat(rows,ignore_index=True)
    reference=pd.read_csv(output/'reference_performance.csv')
    reference=reference.loc[reference.market.isin(table.market.unique())&reference.method.eq('payoff_calibration')].copy()
    reference['method']='current_calibration';table=pd.concat([table,reference],ignore_index=True)
    original=table.loc[table.method.eq('original')].set_index('market').annual_return
    table['gain_over_original_pp']=100*(table.annual_return-table.market.map(original))
    table.to_csv(output/'performance.csv',index=False)
    group=table.groupby('method')
    summary=group[['annual_return','gain_over_original_pp','sharpe','max_drawdown','turnover']].mean()
    summary['markets']=group.market.nunique()
    summary['winning_markets']=group.gain_over_original_pp.apply(lambda x:int((x>1e-10).sum()))
    summary.to_csv(output/'summary.csv')
    pd.concat(audits,ignore_index=True).to_csv(output/'fit_audit.csv',index=False)
    print(summary.to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/rolling_payoff.json')
    parser.add_argument('--markets',nargs='+');parser.add_argument('--summarize-only',action='store_true')
    args=parser.parse_args();plan=json.loads(args.config.read_text());output=ROOT/plan['run_directory'];output.mkdir(parents=True,exist_ok=True)
    reference=output/'reference_performance.csv'
    if not reference.exists():reference.write_bytes((ROOT/'results/method_performance.csv').read_bytes())
    if not args.summarize_only:
        provider=DataProvider(ROOT)
        directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
        for market in args.markets or plan['markets']:
            run_market(provider,plan,output,market,directions);summarize(output)
    else:summarize(output)


if __name__=='__main__':main()
