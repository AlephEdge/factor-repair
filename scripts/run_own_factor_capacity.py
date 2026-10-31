#!/usr/bin/env python3
"""Causal own-factor capacity search and frozen six-market replay."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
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
from factor_repair.data_provider import DataProvider, ResearchData, file_record
from factor_repair.method_comparison import subset, native_signals, permuted_observations
from factor_repair.signal_evaluation import ExecutionSettings,evaluate_signals
from factor_repair.methods import own_factor_capacity as method
from factor_repair.methods import own_factor_transforms as transforms


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+'\n')
    temporary.replace(path)


def log(event,**values):
    print(json.dumps(dict(event=event,**values),default=str),flush=True)


def numerical_sources():
    return [file_record(ROOT/name,ROOT) for name in (
        'src/factor_repair/methods/own_factor_capacity.py',
        'src/factor_repair/data_provider.py','src/factor_repair/signal_evaluation.py',
        'src/factor_repair/execution.py','src/factor_repair/evaluation.py',
        'src/factor_repair/method_comparison.py','src/factor_repair/methods/own_factor_transforms.py')]


def fit_cached(history,cutoff,settings,factors,directions,folder,seed):
    settings=dict(settings)
    if 'fit_name' in settings:settings['name']=settings.pop('fit_name')
    settings.pop('correction_mode',None)
    folder.mkdir(parents=True,exist_ok=True)
    inputs=dict(market=history.market,cutoff=str(cutoff),settings=settings,factors=list(factors),
                directions=directions,seed=seed,data=history.provenance,
                sources=[s for s in numerical_sources() if not s['path'].endswith('own_factor_transforms.py')])
    key=digest(inputs); checkpoint=folder/'model.pkl'; record=folder/'protocol.json'
    if checkpoint.exists() and record.exists():
        previous=json.loads(record.read_text())
        legacy=dict(inputs);legacy.pop('factors')
        if previous['fingerprint'] in (key,digest(legacy)) and previous['checkpoint']['sha256']==file_record(checkpoint,ROOT)['sha256']:
            with checkpoint.open('rb') as stream:model=pickle.load(stream)
            if model['factors']==list(factors):return model
    started=time.monotonic()
    boundary=pd.Timestamp(cutoff)
    start=max(pd.Timestamp('2019-01-01'),boundary-pd.DateOffset(months=int(settings['months'])))
    observation=history.observations
    outcome=history.outcomes
    past=ResearchData(history.market,
        observation.loc[observation.date.ge(start)&observation.date.lt(boundary),
                        ['date','asset','eligible',*factors]],
        outcome.loc[outcome.date.ge(start)&outcome.date.lt(boundary)],pd.DataFrame(),
        {f:history.factors[f] for f in factors},{},history.provenance)
    model=method.fit(past,cutoff=cutoff,factors=factors,directions=directions,params=settings,seed=seed)
    with checkpoint.open('wb') as stream:pickle.dump(model,stream)
    if model['losses']:pd.DataFrame(model['losses']).to_csv(folder/'training_loss.csv',index=False)
    save(record,dict(fingerprint=key,inputs=inputs,record=model['record'],
                     seconds=time.monotonic()-started,checkpoint=file_record(checkpoint,ROOT)))
    return model


def predict(model,frame,factors,directions,amplitude,setting):
    return transforms.predict(model,frame,factors=factors,directions=directions,
        amplitude=amplitude,mode=setting.get('correction_mode','curvature'))


def evaluate(data,signals,settings,end):
    return evaluate_signals(data.execution,signals,settings,outcomes=data.outcomes,
        settled_through=end,prediction_diagnostics=False,include_signal_accounts=True)


def store_evaluation(folder,result,inputs):
    folder.mkdir(parents=True,exist_ok=True)
    files={}
    for name in ('daily','performance','signal_daily','signal_performance'):
        filename=folder/(name+'.parquet')
        getattr(result,name).to_parquet(filename,index=False)
        files[filename.name]=file_record(filename,ROOT)['sha256']
    save(folder/'evaluation.json',dict(complete=True,fingerprint=digest(inputs),inputs=inputs,files=files))


def cached_evaluation(folder,inputs):
    path=folder/'evaluation.json'
    if not path.exists():return False
    record=json.loads(path.read_text())
    return record.get('complete') and record['fingerprint']==digest(inputs) and all(
        (folder/name).exists() and file_record(folder/name,ROOT)['sha256']==sha for name,sha in record['files'].items())


def search(provider,plan,output,directions):
    history=provider.load(plan['selection_market'],start='2019-01-01',end=plan['development'][1],features=[])
    data=subset(history,*plan['development']);factors=list(history.factors)
    execution=ExecutionSettings.from_plan(provider.plan,history.market)
    identity=native_signals(data.observations,factors,directions)
    context=dict(plan=plan,data=history.provenance,execution=asdict(execution),sources=numerical_sources(),directions=directions)
    save(output/'development'/'protocol.json',dict(inputs=context,complete=False))
    folder=output/'development'/'identity'
    inputs=dict(context=context,setting='identity')
    if not cached_evaluation(folder,inputs):
        store_evaluation(folder,evaluate(data,{'identity':identity},execution,plan['development'][1]),inputs)
    performance=[pd.read_parquet(folder/'performance.parquet').assign(family='identity',setting='identity',amplitude=0.)]
    sleeve_paths=[folder/'signal_daily.parquet']
    for setting in plan['settings']:
        folder=output/'development'/setting['name'];inputs=dict(context=context,setting=setting)
        if not cached_evaluation(folder,inputs):
            started=time.monotonic();pieces={str(a):[] for a in plan['amplitudes']}
            for quarter in pd.period_range(*plan['development'],freq='Q'):
                frame=data.observations.loc[data.observations.date.between(quarter.start_time,quarter.end_time)].reset_index(drop=True)
                if frame.empty:continue
                fit_folder=output/'development'/setting.get('fit_name',setting['name'])/'fits'/str(quarter)
                model=fit_cached(history,quarter.start_time,setting,factors,directions,fit_folder,plan['seed'])
                for amplitude in plan['amplitudes']:
                    pieces[str(amplitude)].append(predict(model,frame,factors,directions,amplitude,setting))
                log('development_fit',setting=setting['name'],quarter=str(quarter),seconds=round(time.monotonic()-started,2))
            signals={f"{setting['name']}__a{a:g}":pd.concat(pieces[str(a)],ignore_index=True) for a in plan['amplitudes']}
            result=evaluate(data,signals,execution,plan['development'][1])
            store_evaluation(folder,result,inputs)
        table=pd.read_parquet(folder/'performance.parquet')
        table['family']=setting['family'];table['setting']=setting['name']
        table['amplitude']=table.method.str.rsplit('__a',n=1).str[-1].astype(float)
        performance.append(table);sleeve_paths.append(folder/'signal_daily.parquet')
        pd.concat(performance,ignore_index=True).to_csv(output/'development_performance.csv',index=False)
        log('development_evaluated',setting=setting['name'],best_annual=float(table.annual_return.max()))
    table=pd.concat(performance,ignore_index=True)
    settings={s['name']:s for s in plan['settings']}
    selection={}
    for family in ('polynomial','boosted_tree','mlp'):
        best=table.loc[table.family.eq(family)].sort_values(['annual_return','method'],ascending=[False,True]).iloc[0]
        selection[family]=dict(setting=settings[best.setting],amplitude=float(best.amplitude),
            development_annual_return=float(best.annual_return),candidate=str(best.method))
    # Per-factor choices are made only from development executed sleeve wealth.
    rows=[]
    for path in sleeve_paths:
        d=pd.read_parquet(path,columns=['date','method','signal','net_return'])
        for (name,factor),part in d.groupby(['method','signal'],sort=False):
            rows.append(dict(candidate=name,factor=factor,log_wealth=float(np.log1p(part.net_return).sum())))
    factor_scores=pd.DataFrame(rows);factor_scores.to_csv(output/'development_factor_scores.csv',index=False)
    selected={}
    for factor in factors:
        options=factor_scores.loc[factor_scores.factor.eq(factor)].copy()
        options['identity']=options.candidate.eq('identity')
        best=options.sort_values(['log_wealth','identity','candidate'],ascending=[False,False,True]).iloc[0]
        if best.candidate=='identity':selected[factor]=dict(setting=None,amplitude=0.,candidate='identity')
        else:
            name,amplitude=best.candidate.rsplit('__a',1)
            selected[factor]=dict(setting=settings[name],amplitude=float(amplitude),candidate=best.candidate)
    selection['per_factor']=selected
    frozen=dict(selection=selection,context=context,complete=True,
        criterion='Pre-2024 Nasdaq100 executed net CAGR; one global setting per family and separately per-factor sleeve log wealth',
        references={'public_method_protocol':file_record(ROOT/'results/method_protocol.json',ROOT)},
        limitations=plan['interpretation'])
    save(output/'selection.json',frozen)
    save(output/'development'/'protocol.json',dict(inputs=context,complete=True))
    log('selection_frozen',families={k:{a:b for a,b in v.items() if a!='setting'} for k,v in selection.items() if k!='per_factor'},
        per_factor_nonzero=sum(v['amplitude']>0 for v in selected.values()))
    return frozen


def replay(provider,plan,output,directions,selection,market):
    folder=output/'markets'/market
    history=provider.load(market,start='2019-01-01',end=plan['test'][1],features=[])
    data=subset(history,*plan['test']);factors=list(history.factors)
    execution=ExecutionSettings.from_plan(provider.plan,market)
    inputs=dict(selection=file_record(output/'selection.json',ROOT),data=history.provenance,
        execution=asdict(execution),sources=numerical_sources(),test=plan['test'],seed=plan['seed'])
    if cached_evaluation(folder,inputs):log('replay_reused',market=market);return
    choices=selection['selection'];pieces={k:[] for k in ['polynomial','boosted_tree','mlp','per_factor']}
    records=[]
    needed={v['setting']['name']:v['setting'] for k,v in choices.items() if k!='per_factor'}
    for value in choices['per_factor'].values():
        if value['setting'] is not None:needed[value['setting']['name']]=value['setting']
    for quarter in pd.period_range(*plan['test'],freq='Q'):
        frame=data.observations.loc[data.observations.date.between(quarter.start_time,quarter.end_time)].reset_index(drop=True)
        if frame.empty:continue
        originals=native_signals(frame,factors,directions)
        mixed=originals.copy();models={}
        for name,setting in needed.items():
            # Each factor needs just its selected own-input head. Global family
            # winners use all heads; other settings fit only selected factors.
            global_setting=any(k!='per_factor' and v['setting']['name']==name for k,v in choices.items())
            fit_factors=factors if global_setting else [f for f,v in choices['per_factor'].items()
                if v['setting'] is not None and v['setting']['name']==name]
            model=fit_cached(history,quarter.start_time,setting,fit_factors,directions,
                             folder/'fits'/str(quarter)/name,plan['seed'])
            models[name]=model
            for factor in fit_factors:
                choice=choices['per_factor'][factor]
                if choice['setting'] is not None and choice['setting']['name']==name:
                    mixed[factor]=predict(model,frame,[factor],directions,choice['amplitude'],setting)[factor]
            records.append(dict(quarter=str(quarter),setting=name,factors=fit_factors,record=model['record']))
        for family in ('polynomial','boosted_tree','mlp'):
            chosen=choices[family]
            pieces[family].append(predict(models[chosen['setting']['name']],frame,
                factors,directions,chosen['amplitude'],chosen['setting']))
        pieces['per_factor'].append(mixed)
        log('replay_quarter',market=market,quarter=str(quarter),fitted_settings=len(needed))
    signals={name:pd.concat(values,ignore_index=True) for name,values in pieces.items()}
    signals['original']=native_signals(data.observations,factors,directions)
    result=evaluate(data,signals,execution,plan['test'][1])
    store_evaluation(folder,result,inputs)
    save(folder/'fit_records.json',records)
    for name,frame in signals.items():
        if name!='original':frame.to_parquet(folder/(name+'_signals.parquet'),index=False)
    log('replay_complete',market=market,performance=result.performance[['method','annual_return','sharpe']].to_dict('records'))
    del history,data,signals,result;gc.collect()


def summarize(output):
    parts=[]
    for path in sorted((output/'markets').glob('*/performance.parquet')):
        parts.append(pd.read_parquet(path).assign(market=path.parent.name))
    if not parts:return
    table=pd.concat(parts,ignore_index=True)
    reference=pd.read_csv(ROOT/'results/method_performance.csv')
    reference=reference.loc[reference.method.eq('payoff_calibration')].copy()
    reference['method']='current_calibration'
    table=pd.concat([table,reference.loc[reference.market.isin(table.market.unique())]],ignore_index=True)
    original=table.loc[table.method.eq('original')].set_index('market').annual_return
    table['gain_over_original_pp']=100*(table.annual_return-table.market.map(original))
    table.to_csv(output/'performance.csv',index=False)
    numeric=['annual_return','gain_over_original_pp','sharpe','max_drawdown','turnover']
    means=table.groupby('method')[numeric].mean()
    means['markets']=table.groupby('method').market.nunique()
    means['winning_markets']=table.groupby('method').gain_over_original_pp.apply(lambda x:int((x>1e-10).sum()))
    means.to_csv(output/'summary.csv')
    log('summary',results=means.reset_index().to_dict('records'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/own_factor_capacity.json')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--phase',choices=['all','search','replay','summarize'],default='all')
    parser.add_argument('--markets',nargs='+')
    args=parser.parse_args();plan=json.loads(args.config.read_text())
    output=args.output or ROOT/plan['run_directory'];output.mkdir(parents=True,exist_ok=True)
    provider=DataProvider(ROOT)
    directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    if args.phase in ('all','search'):selection=search(provider,plan,output,directions)
    elif args.phase=='replay':selection=json.loads((output/'selection.json').read_text())
    if args.phase in ('all','replay'):
        for market in args.markets or plan['markets']:
            replay(provider,plan,output,directions,selection,market)
            summarize(output)
    elif args.phase=='summarize':summarize(output)


if __name__=='__main__':main()
