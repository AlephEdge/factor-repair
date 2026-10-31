#!/usr/bin/env python3
"""Replay frozen signals to describe individual-factor and family repair rates."""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import argparse
from dataclasses import asdict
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
from factor_repair.data_provider import DataProvider, file_record
from factor_repair.method_comparison import subset, native_signals, condition_signals, method_module
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals
from factor_repair.factor_statistics import descriptive_tables, factor_groups, ranking_statistics


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(source,output,groups_path):
    record=json.loads((source/'protocol.json').read_text());plan=record['plan'];factors=record['factors']
    groups=json.loads(groups_path.read_text());factor_groups(groups,factors)
    provider=DataProvider(ROOT)
    directions=json.loads((ROOT/plan['directions']).read_text())['directions']
    models={}
    for name in plan['methods']:
        if name=='condition' and name not in plan.get('method_modules',{}):continue
        module=method_module(plan,name);folder=source/'models'/name
        fit_record=json.loads((folder/'protocol.json').read_text())
        if digest(Path(module.__file__))!=fit_record['inputs']['method_source']['sha256']:
            raise ValueError(f'{name}: source changed since the frozen fit')
        with (folder/'model.pkl').open('rb') as stream:models[name]=(module,pickle.load(stream))
    output.mkdir(parents=True,exist_ok=True)
    for market in record['markets']:
        started=time.monotonic();folder=output/'markets'/market;folder.mkdir(parents=True,exist_ok=True)
        inputs=dict(source_protocol=digest(source/'protocol.json'),market=market,
            source_market_protocol=digest(source/'markets'/market/'protocol.json'),
            groups=digest(groups_path),code=[file_record(ROOT/path,ROOT) for path in [
                'src/factor_repair/execution.py','src/factor_repair/signal_evaluation.py',
                'src/factor_repair/factor_statistics.py','scripts/report_factor_statistics.py']],
            models={name:digest(source/'models'/name/'model.pkl') for name in models})
        fingerprint=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
        protocol=folder/'protocol.json'
        if protocol.exists():
            previous=json.loads(protocol.read_text())
            if previous['fingerprint']==fingerprint and all((folder/name).exists() and digest(folder/name)==value for name,value in previous['files'].items()):
                print(f'Reusing factor accounts: {market}',flush=True);continue
        print(f'Loading {market}',flush=True)
        history=provider.load(market,start=plan['train'][0],end=plan['test'][1])
        data=subset(history,*plan['test'])
        settled=(data.outcomes.label_end<=pd.Timestamp(plan['test'][1])).groupby(data.outcomes.date).all()
        data=subset(data,plan['test'][0],settled[settled].index.max())
        settings=ExecutionSettings.from_plan(provider.plan,market)
        native=native_signals(data.observations,factors,directions)
        published_daily=pd.read_csv(source/'markets'/market/'daily.csv');published_daily['date']=pd.to_datetime(published_daily.date)
        published_metrics=pd.read_csv(source/'markets'/market/'performance.csv').set_index('method')
        daily=[];performance=[];rankings=[];aggregates=[];aggregate_performance=[]
        for name in ['original',*plan['methods']]:
            if name=='original':table=native
            elif name=='condition' and name not in models:
                operations=pd.read_csv(ROOT/'runs/unified_six_markets'/market/'base_operations.csv')
                table=condition_signals(data.observations,factors,directions,operations)
            else:
                module,model=models[name]
                table=module.predict(model,data.observations,factors=factors,directions=directions,history=history)
            rank=ranking_statistics(data.observations,native,table,factors)
            rank['market']=market;rank['method']=name;rankings.append(rank)
            result=evaluate_signals(data.execution,{name:table},settings,
                outcomes=data.outcomes,settled_through=plan['test'][1],
                prediction_diagnostics=False,include_signal_accounts=True)
            actual=result.daily[['date','net_return','cost','turnover','cash_weight']].sort_values('date').reset_index(drop=True)
            expected=published_daily.loc[published_daily.method.eq(name),actual.columns].sort_values('date').reset_index(drop=True)
            pd.testing.assert_frame_equal(actual,expected,check_dtype=False,atol=1e-12,rtol=1e-10)
            for field in ['annual_return','net_total_return','sharpe','max_drawdown']:
                if not np.isclose(result.performance.iloc[0][field],published_metrics.loc[name,field],atol=1e-10,rtol=1e-9):
                    raise ValueError(f'{market}/{name}: replay does not reproduce published {field}')
            for collection,frame in [(daily,result.signal_daily),(performance,result.signal_performance),
                                     (aggregates,result.daily),(aggregate_performance,result.performance)]:
                frame['market']=market;collection.append(frame)
            print(f'Complete {market}: {name}; {time.monotonic()-started:.1f}s',flush=True)
            del table,result
        pd.concat(daily,ignore_index=True).to_parquet(folder/'signal_daily.parquet',index=False)
        for filename,parts in [('signal_performance.csv',performance),('ranking.csv',rankings),
                               ('aggregate_daily.csv',aggregates),('aggregate_performance.csv',aggregate_performance)]:
            pd.concat(parts,ignore_index=True).to_csv(folder/filename,index=False)
        files={name:digest(folder/name) for name in ['signal_daily.parquet','signal_performance.csv','ranking.csv','aggregate_daily.csv','aggregate_performance.csv']}
        protocol.write_text(json.dumps(dict(inputs=inputs,fingerprint=fingerprint,files=files,
            factors=factors,data=history.provenance,execution=asdict(settings),aggregate_matches_published=True,
            seconds=time.monotonic()-started),indent=2)+'\n')
    return record,groups


def recorded_replay(source,output,groups_path):
    """Verify recorded accounts before recalculating descriptive tables only."""
    record=json.loads((source/'protocol.json').read_text())
    groups=json.loads(groups_path.read_text());factor_groups(groups,record['factors'])
    for market in record['markets']:
        folder=output/'markets'/market
        protocol=json.loads((folder/'protocol.json').read_text())
        expected=dict(source_protocol=digest(source/'protocol.json'),market=market,
            source_market_protocol=digest(source/'markets'/market/'protocol.json'),
            groups=digest(groups_path))
        if any(protocol['inputs'].get(key)!=value for key,value in expected.items()):
            raise ValueError(f'{market}: recorded accounts use different experiment inputs')
        if protocol.get('factors')!=record['factors'] or not protocol.get('aggregate_matches_published'):
            raise ValueError(f'{market}: recorded accounts have not passed the aggregate replay check')
        for name,sha256 in protocol['files'].items():
            if not (folder/name).is_file() or digest(folder/name)!=sha256:
                raise ValueError(f'{market}: recorded account file changed: {name}')
    return record,groups


def publish(source,output,destination,record,groups):
    markets=record['markets'];plan=record['plan'];factors=record['factors']
    performance=pd.concat([pd.read_csv(output/'markets'/m/'signal_performance.csv') for m in markets],ignore_index=True)
    daily=pd.concat([pd.read_parquet(output/'markets'/m/'signal_daily.parquet') for m in markets],ignore_index=True)
    ranking=pd.concat([pd.read_csv(output/'markets'/m/'ranking.csv') for m in markets],ignore_index=True)
    tables=descriptive_tables(performance,daily,ranking,factor_groups(groups,factors),plan['test'][1])
    aggregate=pd.concat([pd.read_csv(output/'markets'/m/'aggregate_performance.csv') for m in markets],ignore_index=True).set_index(['market','method'])
    methods=plan['methods'];base=aggregate.xs('original',level='method')
    tables['by_method']['aggregate_annual_gain_pp']=tables['by_method'].method.map({name:
        100*(aggregate.xs(name,level='method').annual_return-base.annual_return).mean() for name in methods})
    comparison=pd.read_csv(source/'comparison.csv')
    tables['by_method']['repair_dependence_pp']=tables['by_method'].method.map(
        comparison.groupby('method').repair_dependence_pp.mean())
    original_ic=pd.read_csv(source/'prediction.csv')
    before=original_ic[original_ic.method.eq('original')][['market','signal','rank_ic']].rename(columns={'signal':'factor','rank_ic':'original_rank_ic'})
    after=original_ic[original_ic.method.ne('original')][['market','method','signal','rank_ic']].rename(columns={'signal':'factor'})
    tables['cases']=tables['cases'].merge(after,on=['market','method','factor'],validate='one_to_one').merge(before,on=['market','factor'],validate='many_to_one')
    tables['cases']['rank_ic_gain']=tables['cases'].rank_ic-tables['cases'].original_rank_ic
    destination.mkdir(parents=True,exist_ok=True)
    files=[]
    for key,table in tables.items():
        name=f'factor_repair_{key}.csv';table.to_csv(destination/name,index=False);files.append(name)
    protocol=dict(source=source.relative_to(ROOT).as_posix(),source_protocol_sha256=digest(source/'protocol.json'),
        statistics_code=[file_record(ROOT/path,ROOT) for path in [
            'src/factor_repair/factor_statistics.py','scripts/report_factor_statistics.py']],
        descriptive_inputs=[file_record(source/name,ROOT) for name in ['prediction.csv','comparison.csv']],
        markets=markets,factors=factors,methods=methods,test=plan['test'],
        success='paired net cumulative return improves; same market/factor/date range and execution',
        numerical_return_tolerance=1e-10,
        denominators='six full-period market cells per factor; 60 market-quarter cells per factor, including partial2026Q2',
        no_change='ranking and account-path changes recorded separately; no action is a tie, never a repair win',
        group_aggregation='equal-weight daily factor account returns within each group, compound, then average paired annual gains across markets',
        comparison_note='mean individual-factor CAGR improvement is distinct from CAGR improvement of an equal-weight daily account',
        quarterly='continuous held accounts; quarterly returns are slices, not fresh cash simulations',
        drawdown='positive drawdown_gain_pp means original maximum drawdown minus repaired maximum drawdown: improvement',
        paired_contrast='repair_dependence_pp reuses the frozen comparison: 25200*mean[(B-A)-(Bpi-Api)]; arithmetic annualized percentage points, not a CAGR difference or causal proof',
        limitations='descriptive dependent observations, not estimated independent success probabilities or significance tests',
        groups=groups,records=[json.loads((output/'markets'/m/'protocol.json').read_text()) for m in markets])
    (destination/'factor_statistics_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');files.append('factor_statistics_protocol.json')
    manifest_path=destination/'manifest.json';manifest=json.loads(manifest_path.read_text())
    records={row['path']:row for row in manifest['files']}
    for name in files:records[name]=dict(path=name,bytes=(destination/name).stat().st_size,sha256=digest(destination/name),source=output.relative_to(ROOT).as_posix())
    manifest['files']=[records[name] for name in sorted(records)];manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'protocol.json').write_text(json.dumps(dict(complete=True,files=files,source=protocol['source'],source_protocol_sha256=protocol['source_protocol_sha256']),indent=2)+'\n')
    print(tables['by_method'].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'runs/method_selected')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/factor_statistics')
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--summarize-only',action='store_true',help='verify and summarize recorded individual accounts without model inference or backtesting')
    args=parser.parse_args()
    load=recorded_replay if args.summarize_only else replay
    record,groups=load(args.source.resolve(),args.output.resolve(),ROOT/'configs/factor_groups.json')
    publish(args.source.resolve(),args.output.resolve(),args.results.resolve(),record,groups)
