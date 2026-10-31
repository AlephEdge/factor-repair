#!/usr/bin/env python3
"""One finite recovery search, 2023 selection, frozen six-market replay."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import argparse
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from factor_repair.data_provider import DataProvider,file_record
from factor_repair.method_comparison import subset,native_signals,permuted_observations
from factor_repair.coarse_tuning import recent_training
from factor_repair.signal_evaluation import ExecutionSettings
from factor_repair.methods import measurement_recovery as original
from factor_repair.methods import measurement_variants as variants
from scripts.run_coarse_tuning import valid_data,measurement,save,signature


def grid():
    return [dict(mode='dense',months=m,sigma=s,rate=1.) for m,s in [(6,.1),(6,.3),(24,.3)]]+[
        dict(mode='sparse',months=m,sigma=.6,rate=r) for m,r in [(6,.1),(6,.3),(24,.1)]]+[
        dict(mode='masked',months=m,sigma=0.,rate=.25) for m in [6,24]]


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    provider=DataProvider(ROOT);plan=json.loads((ROOT/'configs/method_selected.json').read_text())
    factors=list(provider.factors);directions=json.loads((ROOT/plan['directions']).read_text())['directions']
    modeled=[f for f in factors if f not in original.PASSTHROUGH_FACTORS]
    sources=[file_record(ROOT/name,ROOT) for name in ['scripts/search_measurement_repair.py','src/factor_repair/methods/measurement_variants.py',
        'src/factor_repair/methods/measurement_recovery.py','src/factor_repair/signal_evaluation.py','src/factor_repair/execution.py',
        'src/factor_repair/data_provider.py','src/factor_repair/method_comparison.py','src/factor_repair/coarse_tuning.py','scripts/run_coarse_tuning.py']]
    history=provider.load('nasdaq100',start='2019-01-01',end='2023-12-31')
    train=subset(history,*plan['train']);validation=subset(history,*plan['validation']);data=valid_data(history,plan['validation'])
    settings=ExecutionSettings.from_plan(provider.plan,'nasdaq100')
    spec=dict(sources=sources,grid=grid(),blends=[(.25,0.),(.5,0.),(1.,0.),(.5,2.)],seed=7,directions=directions,
        selection='maximum 2023 Nasdaq100 net CAGR separately per corruption family; daily execution; identity fallback reported',
        max_epochs=150,patience=10,training=history.provenance,test=plan['test'],frequencies=['daily','monthly'])
    fingerprint=signature(spec)
    save(output/'protocol.json',dict(complete=False,inputs=spec,fingerprint=fingerprint,
        limitations='Development replay, not untouched confirmation. Fixed one permutation seed is a diagnostic, not a significance test.'))
    native=native_signals(data.observations,factors,directions)
    baseline=measurement(data,{'original':native},settings,plan['validation'][1]).performance.iloc[0].to_dict()
    rows=[]
    val_frame=original._sample(original._eligible_period(validation,factors,None,None),50000,9)
    val_values=original._values(val_frame,modeled,directions)
    for p in grid():
        key=signature(dict(parameters=p,fingerprint=fingerprint))[:16];folder=output/'search'/key;folder.mkdir(parents=True,exist_ok=True)
        checkpoint=folder/'model.pkl';cached=folder/'results.json'
        if cached.exists():
            record=json.loads(cached.read_text())
            if record['model_sha256']!=file_record(checkpoint,ROOT)['sha256']:raise ValueError('Model changed')
            rows.extend(record['rows']);print('Reuse',p,flush=True);continue
        started=time.monotonic()
        frame=original._sample(original._eligible_period(recent_training(train,p['months']),factors,None,None),200000,8)
        model,losses=variants.fit(original._values(frame,modeled,directions),val_values,factors,modeled,directions,p)
        losses.to_csv(folder/'training_loss.csv',index=False)
        with checkpoint.open('wb') as stream:pickle.dump(model,stream)
        print('Trained',p,'epochs',len(losses),flush=True)
        predicted=variants.estimates(model,original._values(data.observations,modeled,directions))
        records=[]
        for weight,gate in spec['blends']:
            name=f'{key}_w{weight:g}_g{gate:g}'
            signals=variants.signals(model,data.observations,weight,gate,estimate=predicted)
            measured=measurement(data,{'candidate':signals},settings,plan['validation'][1])
            perf=measured.performance.iloc[0].to_dict()
            row=dict(key=key,name=name,mode=p['mode'],parameters=p,weight=weight,gate=gate,
                model=str(checkpoint.relative_to(ROOT)),model_sha256=file_record(checkpoint,ROOT)['sha256'],
                validation_gain_pp=100*(perf['annual_return']-baseline['annual_return']),**perf)
            records.append(row)
            print('Validate',name,'gain pp',round(row['validation_gain_pp'],4),flush=True)
        rows.extend(records);save(cached,dict(rows=records,model_sha256=file_record(checkpoint,ROOT)['sha256']))
        pd.DataFrame(rows).to_csv(output/'candidates.csv',index=False)
        print('Finished fit seconds',round(time.monotonic()-started),flush=True)
    selected={mode:max([r for r in rows if r['mode']==mode],key=lambda r:r['annual_return']) for mode in ['dense','sparse','masked']}
    save(output/'selection.json',dict(selected=selected,baseline=baseline))
    # Freeze selection BEFORE any six-market test returns are read.
    for market in provider.plan['markets']:
        folder=output/'markets'/market;folder.mkdir(parents=True,exist_ok=True)
        done=folder/'complete.json'
        if done.exists():
            record=json.loads(done.read_text())
            if record['fingerprint']!=fingerprint:raise ValueError('Replay cache mismatch')
            if any(file_record(folder/n,ROOT)['sha256']!=h for n,h in record['files'].items()):raise ValueError('Replay changed')
            print('Reuse replay',market,flush=True);continue
        history=provider.load(market,start='2019-01-01',end=plan['test'][1]);data=valid_data(history,plan['test'])
        settings=ExecutionSettings.from_plan(provider.plan,market)
        shuffled=permuted_observations(data.observations,factors,plan['permutation_seed'])
        all_daily=[];all_performance=[]
        def evaluate(name,real,permuted):
            for frequency in ['daily','monthly']:
                result=measurement(data,{name:real,'permuted_'+name:permuted},settings,plan['test'][1],frequency)
                for collection,table in [(all_daily,result.daily),(all_performance,result.performance)]:
                    table['market']=market;table['frequency']=frequency;collection.append(table)
            print('Replay',market,name,flush=True)
        evaluate('original',native_signals(data.observations,factors,directions),native_signals(shuffled,factors,directions))
        with (ROOT/'runs/method_comparison/models/measurement_recovery/model.pkl').open('rb') as stream:old=pickle.load(stream)
        evaluate('old',original.predict(old,data.observations,factors=factors,directions=directions),original.predict(old,shuffled,factors=factors,directions=directions))
        for mode,chosen in selected.items():
            path=ROOT/chosen['model']
            if file_record(path,ROOT)['sha256']!=chosen['model_sha256']:raise ValueError('Selected checkpoint changed')
            with path.open('rb') as stream:model=pickle.load(stream)
            real=variants.signals(model,data.observations,chosen['weight'],chosen['gate'])
            permuted=variants.signals(model,shuffled,chosen['weight'],chosen['gate'])
            evaluate(mode,real,permuted)
        pd.concat(all_daily,ignore_index=True).to_csv(folder/'daily.csv',index=False)
        pd.concat(all_performance,ignore_index=True).to_csv(folder/'performance.csv',index=False)
        save(done,dict(fingerprint=fingerprint,data=history.provenance,
            files={n:file_record(folder/n,ROOT)['sha256'] for n in ['daily.csv','performance.csv']}))
    report(output,provider,selected,baseline)
    save(output/'protocol.json',dict(complete=True,inputs=spec,fingerprint=fingerprint,selection=selected,
        limitations='Development replay, not untouched confirmation. Single fixed-path permutation diagnostic.'))


def report(output,provider,selected,baseline):
    perf=pd.concat([pd.read_csv(output/'markets'/m/'performance.csv') for m in provider.plan['markets']],ignore_index=True)
    daily=pd.concat([pd.read_csv(output/'markets'/m/'daily.csv') for m in provider.plan['markets']],ignore_index=True)
    rows=[]
    for (market,frequency),part in daily.groupby(['market','frequency']):
        p=part.pivot(index='date',columns='method',values='net_return')
        summary=perf[perf.market.eq(market)&perf.frequency.eq(frequency)].set_index('method')
        for method in ['old','dense','sparse','masked']:
            row=dict(market=market,frequency=frequency,method=method,
                gain_pp=100*(summary.loc[method,'annual_return']-summary.loc['original','annual_return']),
                gain_over_old_pp=100*(summary.loc[method,'annual_return']-summary.loc['old','annual_return']),
                paired_contrast_pp=25200*((p[method]-p.original)-(p['permuted_'+method]-p.permuted_original)).mean())
            row.update({k:summary.loc[method,k] for k in ['annual_return','sharpe','max_drawdown'] if k in summary})
            rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(output/'comparison.csv',index=False);perf.to_csv(output/'performance.csv',index=False)
    dest=ROOT/'results'
    summary.to_csv(dest/'measurement_repair_comparison.csv',index=False)
    pd.read_csv(output/'candidates.csv').to_csv(dest/'measurement_repair_candidates.csv',index=False)
    print(summary.groupby(['frequency','method'])[['gain_pp','paired_contrast_pp']].mean().to_string(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'runs/measurement_repair')
    run(parser.parse_args().output)
