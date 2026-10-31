#!/usr/bin/env python3
"""Coarsely tune five frozen families on 2023, then replay six markets."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
from importlib import import_module
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
import time
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from factor_repair.data_provider import DataProvider, file_record
from factor_repair.method_comparison import subset, native_signals, condition_signals, permuted_observations
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals
from factor_repair.coarse_tuning import MODULES, fit_candidate, predict_candidate, execution_schedule


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str)+'\n')
    temp.replace(path)


def numerical_inputs(inputs):
    """Evaluation caches depend on numerical code, not runner error handling."""
    result=dict(inputs)
    result['sources']=[row for row in inputs['sources'] if row['path']!='scripts/run_coarse_tuning.py']
    return result


def model_path(source, method):
    return source/'models'/method/'model.pkl'


def reference(method, source, parameters, observations, history, factors, directions, settings):
    if method == 'condition':
        ops = pd.read_csv(ROOT/'runs/unified_six_markets'/history.market/'base_operations.csv')
        return condition_signals(observations, factors, directions, ops)
    with model_path(source, method).open('rb') as stream:
        model = pickle.load(stream)
    return predict_candidate(method, model, parameters, observations, history, factors, directions, settings)[0]


def valid_data(history, period):
    data = subset(history, *period)
    settled = data.outcomes.groupby('date').label_end.max() <= pd.Timestamp(period[1])
    return subset(data, period[0], settled[settled].index.max())


def measurement(data, signals, settings, end, frequency='daily'):
    return evaluate_signals(execution_schedule(data.execution, frequency), signals, settings,
        outcomes=data.outcomes, settled_through=end, prediction_diagnostics=False)


def search(provider, plan, source_plan, output, methods):
    history = provider.load(plan['selection_market'], start=source_plan['train'][0], end=plan['selection_period'][1])
    train = subset(history, *source_plan['train']); validation = subset(history, *plan['selection_period'])
    data = valid_data(history, plan['selection_period'])
    settings = ExecutionSettings.from_plan(provider.plan, history.market)
    train.provenance['execution_settings'] = asdict(settings)
    validation.provenance['execution_settings'] = asdict(settings)
    factors = list(history.factors)
    directions = json.loads((ROOT/source_plan['directions']).read_text())['directions']
    source = ROOT/source_plan['run_directory']
    inputs = dict(data=history.provenance, seed=source_plan['seed'], directions=directions,
        execution=asdict(settings), config=plan,
        sources=[file_record(ROOT/name, ROOT) for name in ['scripts/run_coarse_tuning.py',
            'src/factor_repair/coarse_tuning.py', 'src/factor_repair/execution.py',
            'src/factor_repair/signal_evaluation.py', 'src/factor_repair/evaluation.py',
            'src/factor_repair/method_comparison.py', 'src/factor_repair/data_provider.py']],
        method_sources={name: file_record(Path(import_module(path).__file__), ROOT) for name,path in MODULES.items()},
        checkpoints={name: file_record(model_path(source,name),ROOT) for name in MODULES},
        reference_condition=file_record(ROOT/'runs/unified_six_markets'/history.market/'base_operations.csv',ROOT))
    fingerprint = signature(inputs)
    previous_path=output/'search_protocol.json'
    cache_history=[]
    if previous_path.exists():
        previous=json.loads(previous_path.read_text())
        cache_history=previous.get('cache_history',[])
        if numerical_inputs(previous['inputs'])==numerical_inputs(inputs):
            fingerprint=previous['fingerprint']
            if previous['inputs']!=inputs:
                cache_history.append(dict(previous_orchestration=previous['inputs']['sources'][0],
                    reason='numerical sources, data, grids and seed unchanged; retain completed model/evaluation cells after runner error-handling update'))
    save(output/'search_protocol.json', dict(inputs=inputs, fingerprint=fingerprint,
        numerical_fingerprint=signature(numerical_inputs(inputs)),cache_history=cache_history,
        search_budget={method: 1+sum(len(values)-1 for values in plan['methods'][method]['grid'].values()) for method in methods},
        untouched_confirmation=False))
    selection = {}; candidate_rows = []; evidence_cache = {}
    for method in methods:
        spec = plan['methods'][method]; defaults = spec['defaults']; folder = output/'search'/method
        folder.mkdir(parents=True, exist_ok=True)
        before = reference(method, source, defaults, data.observations, history, factors, directions, settings)
        initial = measurement(data, {'reference': before}, settings, plan['selection_period'][1])
        ref_performance = initial.performance.iloc[0].to_dict()
        initial.daily.to_csv(folder/'reference_daily.csv', index=False)
        save(folder/'reference_performance.json', ref_performance)
        completed = {}
        def evaluate(parameters, axis):
            key = signature(dict(method=method, parameters=parameters, search=fingerprint))[:20]
            dest = folder/key; dest.mkdir(parents=True, exist_ok=True)
            saved = dest/'result.json'
            if key in completed:
                return completed[key]
            if saved.exists():
                record = json.loads(saved.read_text())
                if record['fingerprint'] == fingerprint and all((dest/name).exists() and file_record(dest/name,ROOT)['sha256']==digest for name,digest in record['files'].items()):
                    print(f'Reuse {method}: {parameters}', flush=True)
                    completed[key] = record
                    return record
            started = time.monotonic()
            # Changing only online cadence does not refit the identical prior.
            fit_parameters = {k:v for k,v in parameters.items() if k!='update_months'}
            fit_key = signature(dict(method=method, parameters=fit_parameters, search=fingerprint))[:20]
            fit_folder = output/'fits'/method/fit_key; fit_folder.mkdir(parents=True, exist_ok=True)
            checkpoint = fit_folder/'model.pkl'
            if checkpoint.exists():
                with checkpoint.open('rb') as stream: model = pickle.load(stream)
            elif parameters == defaults and method != 'condition':
                with model_path(source,method).open('rb') as stream: model = pickle.load(stream)
                with checkpoint.open('wb') as stream: pickle.dump(model,stream)
            else:
                try:
                    with (fit_folder/'fit.log').open('w') as log, redirect_stdout(log):
                        model = fit_candidate(method, parameters, train, validation, factors, directions,
                            fit_folder, source_plan['seed'])
                except ValueError as error:
                    if str(error)!='Insufficient complete historical meta-learning episodes':
                        raise
                    record=dict(method=method,key=key,axis=axis,parameters=parameters,
                        performance=dict(annual_return=None,invalid_reason=str(error)),eligible=False,
                        fingerprint=fingerprint,files={},seconds=time.monotonic()-started)
                    save(saved,record);completed[key]=record
                    print(f'Infeasible {method}/{axis}: {error}',flush=True)
                    return record
                with checkpoint.open('wb') as stream: pickle.dump(model,stream)
            print(f'Validate {method} axis={axis}: {parameters}', flush=True)
            table, decisions = predict_candidate(method, model, parameters, data.observations, history,
                factors, directions, settings, evidence_cache)
            result = measurement(data, {'candidate': table}, settings, plan['selection_period'][1])
            result.daily.to_csv(dest/'daily.csv', index=False)
            performance = result.performance.iloc[0].to_dict()
            save(dest/'decisions.json', decisions)
            files={name:file_record(dest/name,ROOT)['sha256'] for name in ['daily.csv','decisions.json']}
            record = dict(method=method, key=key, axis=axis, parameters=parameters, performance=performance,
                fingerprint=fingerprint, model=checkpoint.relative_to(ROOT).as_posix(),
                model_sha256=file_record(checkpoint,ROOT)['sha256'], files=files, seconds=time.monotonic()-started)
            save(saved,record);completed[key]=record
            print(f'Complete {method} {axis}: validation CAGR={performance["annual_return"]:.6f}; {record["seconds"]:.1f}s', flush=True)
            return record
        incumbent = evaluate(dict(defaults), 'defaults')
        for axis, values in spec['grid'].items():
            anchor = dict(incumbent['parameters'])
            for value in values:
                proposal = dict(anchor, **{axis:value})
                trial = evaluate(proposal, axis)
                if trial.get('eligible',True) and trial['performance']['annual_return'] > incumbent['performance']['annual_return']+1e-12:
                    incumbent = trial
                row=dict(trial['performance'], axis=axis, value=value, key=trial['key'], parameters=json.dumps(proposal,sort_keys=True))
                row['method']=method;candidate_rows.append(row)
                pd.DataFrame(candidate_rows).to_csv(output/'candidates.csv',index=False)
        chosen=dict(incumbent, reference=False, reference_performance=ref_performance)
        if ref_performance['annual_return'] >= incumbent['performance']['annual_return']-1e-12:
            chosen=dict(method=method, reference=True, parameters=defaults, performance=ref_performance,
                reference_performance=ref_performance, fingerprint=fingerprint)
        selection[method]=chosen
        save(output/'selection.json', selection)
        print(f'Selected {method}: reference={chosen["reference"]} {chosen["parameters"]}',flush=True)
    return selection, factors, directions, fingerprint


def replay(provider, plan, source_plan, output, selection, factors, directions, search_fingerprint, markets):
    source = ROOT/source_plan['run_directory']
    for market in markets:
        folder = output/'markets'/market; folder.mkdir(parents=True,exist_ok=True)
        inputs=dict(search=search_fingerprint,selection=selection,market=market,test=source_plan['test'],
            frequencies=plan['execution_frequencies'])
        fingerprint=signature(inputs)
        if (folder/'protocol.json').exists():
            old=json.loads((folder/'protocol.json').read_text())
            if old['fingerprint']==fingerprint and all((folder/name).exists() and file_record(folder/name,ROOT)['sha256']==sha for name,sha in old['files'].items()):
                print(f'Reuse six-market replay {market}',flush=True);continue
        history=provider.load(market,start=source_plan['train'][0],end=source_plan['test'][1])
        data=valid_data(history,source_plan['test']);settings=ExecutionSettings.from_plan(provider.plan,market)
        shuffled=permuted_observations(data.observations,factors,source_plan['permutation_seed'])
        daily=[];metrics=[];evidence_cache={};decisions={}
        started=time.monotonic()
        def measure(real_name,real,permuted):
            for frequency in plan['execution_frequencies']:
                result=measurement(data,{real_name:real,'permuted_'+real_name:permuted},settings,source_plan['test'][1],frequency)
                for collection,table in [(daily,result.daily),(metrics,result.performance)]:
                    table['market']=market;table['frequency']=frequency;collection.append(table)
            print(f'Replay {market}/{real_name}: {time.monotonic()-started:.1f}s',flush=True)
        measure('original',native_signals(data.observations,factors,directions),native_signals(shuffled,factors,directions))
        for method,chosen in selection.items():
            defaults=plan['methods'][method]['defaults']
            real=reference(method,source,defaults,data.observations,history,factors,directions,settings)
            permuted=reference(method,source,defaults,shuffled,history,factors,directions,settings)
            measure('reference_'+method,real,permuted)
            if chosen['reference']:
                measure('tuned_'+method,real,permuted)
            else:
                del real,permuted
                if file_record(ROOT/chosen['model'],ROOT)['sha256']!=chosen['model_sha256']:
                    raise ValueError('Selected model checkpoint changed')
                with (ROOT/chosen['model']).open('rb') as stream:model=pickle.load(stream)
                real,records=predict_candidate(method,model,chosen['parameters'],data.observations,history,factors,directions,settings,evidence_cache)
                permuted,_=predict_candidate(method,model,chosen['parameters'],shuffled,history,factors,directions,settings,evidence_cache)
                decisions[method]=records
                measure('tuned_'+method,real,permuted)
            del real,permuted
        pd.concat(daily,ignore_index=True).to_csv(folder/'daily.csv',index=False)
        pd.concat(metrics,ignore_index=True).to_csv(folder/'performance.csv',index=False)
        save(folder/'decisions.json',decisions)
        save(folder/'protocol.json',dict(inputs=inputs,fingerprint=fingerprint,data=history.provenance,
            execution=asdict(settings),files={name:file_record(folder/name,ROOT)['sha256'] for name in ['daily.csv','performance.csv','decisions.json']}))


def report(plan, source_plan, output, selection, markets):
    performance=pd.concat([pd.read_csv(output/'markets'/m/'performance.csv') for m in markets],ignore_index=True)
    daily=pd.concat([pd.read_csv(output/'markets'/m/'daily.csv') for m in markets],ignore_index=True)
    performance.to_csv(output/'performance.csv',index=False)
    rows=[]
    for (market,frequency),part in daily.groupby(['market','frequency'],sort=False):
        p=part.pivot(index='date',columns='method',values='net_return')
        for method in selection:
            for version in ['reference','tuned']:
                name=version+'_'+method
                rows.append(dict(market=market,frequency=frequency,method=method,version=version,
                    repair_dependence_pp=((p[name]-p.original)-(p['permuted_'+name]-p.permuted_original)).mean()*25200))
    comparison=pd.DataFrame(rows);comparison.to_csv(output/'comparison.csv',index=False)
    save(output/'protocol.json',dict(complete=True,config=plan,source_plan=source_plan,markets=markets,selection=selection))
    print(comparison.to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=ROOT/'configs/coarse_tuning.json')
    parser.add_argument('--methods',nargs='+')
    parser.add_argument('--markets',nargs='+')
    parser.add_argument('--search-only',action='store_true')
    parser.add_argument('--replay-only',action='store_true')
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text());source_plan=json.loads((ROOT/plan['source']).read_text())
    provider=DataProvider(ROOT);output=ROOT/plan['run_directory'];output.mkdir(parents=True,exist_ok=True)
    methods=args.methods or list(plan['methods']);markets=args.markets or list(provider.plan['markets'])
    if set(methods)-set(plan['methods']) or set(markets)-set(provider.plan['markets']):raise ValueError('Unknown method or market')
    if args.replay_only:
        selection=json.loads((output/'selection.json').read_text())
        factors=list(provider.factors);directions=json.loads((ROOT/source_plan['directions']).read_text())['directions']
        fingerprint=json.loads((output/'search_protocol.json').read_text())['fingerprint']
    else:
        selection,factors,directions,fingerprint=search(provider,plan,source_plan,output,methods)
    if not args.search_only:
        replay(provider,plan,source_plan,output,selection,factors,directions,fingerprint,markets)
        report(plan,source_plan,output,selection,markets)


if __name__=='__main__':
    main()
