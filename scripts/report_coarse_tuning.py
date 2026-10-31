#!/usr/bin/env python3
"""Select a common trading frequency using validation only, publish tuning tables."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.run_coarse_tuning import valid_data, measurement, reference, save
from factor_repair.coarse_tuning import predict_candidate
from factor_repair.data_provider import DataProvider,file_record
from factor_repair.method_comparison import native_signals
from factor_repair.signal_evaluation import ExecutionSettings


def validation_execution(plan, source_plan, output):
    """One common frequency for all methods, chosen without test returns."""
    selected=json.loads((output/'selection.json').read_text())
    if set(selected)!=set(plan['methods']):
        raise ValueError('Common execution selection requires all five completed methods')
    provider=DataProvider(ROOT)
    history=provider.load(plan['selection_market'],start=source_plan['train'][0],end=plan['selection_period'][1])
    data=valid_data(history,plan['selection_period'])
    settings=ExecutionSettings.from_plan(provider.plan,history.market)
    factors=list(provider.factors);directions=json.loads((ROOT/source_plan['directions']).read_text())['directions']
    rows=[];cache={};base={}
    native=native_signals(data.observations,factors,directions)
    for frequency in plan['execution_frequencies']:
        base[frequency]=measurement(data,{'original':native},settings,plan['selection_period'][1],frequency).performance.iloc[0].annual_return
    for method,chosen in selected.items():
        if chosen['reference']:
            table=reference(method,ROOT/source_plan['run_directory'],plan['methods'][method]['defaults'],
                data.observations,history,factors,directions,settings)
        else:
            checkpoint=ROOT/chosen['model']
            if file_record(checkpoint,ROOT)['sha256']!=chosen['model_sha256']:raise ValueError('Changed selected checkpoint')
            with checkpoint.open('rb') as stream:model=pickle.load(stream)
            table,_=predict_candidate(method,model,chosen['parameters'],data.observations,history,factors,directions,settings,cache)
        for frequency in plan['execution_frequencies']:
            result=measurement(data,{method:table},settings,plan['selection_period'][1],frequency)
            annual=result.performance.iloc[0].annual_return
            rows.append(dict(method=method,frequency=frequency,annual_return=annual,
                original_annual_return=base[frequency],annual_gain_pp=100*(annual-base[frequency])))
    table=pd.DataFrame(rows);table.to_csv(output/'execution_validation.csv',index=False)
    scores=table.groupby('frequency').annual_gain_pp.mean()
    # Exact ties retain the earlier declared daily/weekly/monthly setting.
    frequency=max(plan['execution_frequencies'],key=lambda name:(scores[name],-plan['execution_frequencies'].index(name)))
    record=dict(selected_frequency=frequency,selection_market=plan['selection_market'],
        period=plan['selection_period'],objective='mean 2023 net CAGR improvement over paired A across all five selected methods',
        values=scores.to_dict(),test_returns_used=False,
        implementation=file_record(Path(__file__).resolve(),ROOT),
        selection_sha256=file_record(output/'selection.json',ROOT)['sha256'])
    save(output/'execution_selection.json',record)
    return table,record


def publish(plan,source_plan,output):
    if not (output/'protocol.json').exists():raise ValueError('Six-market replay has not finished')
    protocol=json.loads((output/'protocol.json').read_text())
    if not protocol['complete'] or len(protocol['markets'])!=6 or len(protocol['selection'])!=5:
        raise ValueError('Publication requires all five methods and six markets')
    search=json.loads((output/'search_protocol.json').read_text())
    recorded_sources=search['inputs']['sources']+list(search['inputs']['method_sources'].values())
    for row in recorded_sources:
        if file_record(ROOT/row['path'],ROOT)['sha256']!=row['sha256']:
            raise ValueError(f'Experiment source changed before publication: {row["path"]}')
    reference_source=ROOT/source_plan['run_directory']
    expected=pd.read_csv(reference_source/'daily.csv')
    replay_audit={}
    for market in protocol['markets']:
        folder=output/'markets'/market
        record=json.loads((folder/'protocol.json').read_text())
        for name,sha in record['files'].items():
            if file_record(folder/name,ROOT)['sha256']!=sha:
                raise ValueError(f'{market}: changed replay output {name}')
        actual=pd.read_csv(folder/'daily.csv')
        actual=actual[actual.frequency.eq('daily')].copy()
        mapping={'original':'original','permuted_original':'permuted_original'}
        for method in protocol['selection']:
            mapping['reference_'+method]=method
            mapping['permuted_reference_'+method]='permuted_'+method
        actual=actual[actual.method.isin(mapping)].copy()
        actual['method']=actual.method.map(mapping)
        columns=['market','method','date','net_return','cost','turnover','cash_weight']
        before=expected.loc[expected.market.eq(market),columns].sort_values(columns[:3]).reset_index(drop=True)
        after=actual[columns].sort_values(columns[:3]).reset_index(drop=True)
        pd.testing.assert_frame_equal(before,after,check_dtype=False,atol=1e-12,rtol=1e-10)
        replay_audit[market]='all original/reference and permuted daily accounts reproduce published values'
        decisions=json.loads((folder/'decisions.json').read_text())
        for records in decisions.values():
            for row in records:
                end=row.get('evidence_label_end_max',row.get('support_label_end_max'))
                decision=row.get('decision')
                if end and decision and not pd.Timestamp(end)<pd.Timestamp(decision):
                    raise ValueError(f'{market}: update used an unsettled historical label')
    validation,selection=validation_execution(plan,source_plan,output)
    frequency=selection['selected_frequency']
    performance=pd.read_csv(output/'performance.csv');comparison=pd.read_csv(output/'comparison.csv')
    actual_architecture={}
    chosen=protocol['selection']['measurement_recovery']
    checkpoint=(reference_source/'models/measurement_recovery/model.pkl') if chosen['reference'] else ROOT/chosen['model']
    with checkpoint.open('rb') as stream:model=pickle.load(stream)
    layers=[layer for layer in model.network if hasattr(layer,'in_features')]
    actual_architecture['measurement_recovery']=[layers[0].in_features]+[layer.out_features for layer in layers]
    results=ROOT/'results'
    files={
        'coarse_tuning_performance.csv':performance.to_csv(index=False),
        'coarse_tuning_comparison.csv':comparison.to_csv(index=False),
        'coarse_tuning_candidates.csv':(output/'candidates.csv').read_text(),
        'coarse_tuning_execution_validation.csv':validation.to_csv(index=False),
        'coarse_tuning_protocol.json':json.dumps(dict(protocol,execution_selection=selection,reference_replay_audit=replay_audit,
            actual_architecture_from_checkpoint=actual_architecture,
            search_protocol=json.loads((output/'search_protocol.json').read_text()),
            market_protocols={market:json.loads((output/'markets'/market/'protocol.json').read_text()) for market in protocol['markets']},
            candidate_search=file_record(output/'search_protocol.json',ROOT),
            files={name:file_record(output/name,ROOT) for name in ['selection.json','candidates.csv','performance.csv','comparison.csv']},
            reporting_source=file_record(Path(__file__).resolve(),ROOT)),indent=2,default=str)+'\n',
    }
    manifest=json.loads((results/'manifest.json').read_text());records={row['path']:row for row in manifest['files']}
    for name,contents in files.items():
        (results/name).write_text(contents)
        records[name]=dict(path=name,bytes=(results/name).stat().st_size,
            sha256=hashlib.sha256((results/name).read_bytes()).hexdigest(),source=output.relative_to(ROOT).as_posix())
    manifest['files']=[records[name] for name in sorted(records)]
    save(results/'manifest.json',manifest)
    print(comparison.to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-only',action='store_true')
    args=parser.parse_args()
    plan=json.loads((ROOT/'configs/coarse_tuning.json').read_text());source_plan=json.loads((ROOT/plan['source']).read_text())
    output=ROOT/plan['run_directory']
    if args.validation_only:
        _,record=validation_execution(plan,source_plan,output)
        print(json.dumps(record,indent=2),flush=True)
    else:publish(plan,source_plan,output)
