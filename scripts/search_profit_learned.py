#!/usr/bin/env python3
"""Finite component search, chronological quarterly predictions, net profit selection."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
import sys,json,time
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import pandas as pd
from factor_repair.methods import profit_learned as method
from factor_repair.data_provider import DataProvider,file_record
from factor_repair.signal_evaluation import ExecutionSettings,evaluate_signals
from scripts.run_coarse_tuning import save,signature,valid_data


def main():
    output=ROOT/'runs/profit_learned';output.mkdir(parents=True,exist_ok=True)
    provider=DataProvider(ROOT);history=provider.load('nasdaq100',start='2019-01-01',end='2023-12-31')
    factors=list(provider.factors);directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    settings=ExecutionSettings.from_plan(provider.plan,'nasdaq100')
    data=valid_data(history,['2022-01-01','2023-12-31'])
    sources=[file_record(ROOT/path,ROOT) for path in [
        'src/factor_repair/methods/profit_learned.py',
        'src/factor_repair/methods/refined_learned_repair.py',
        'scripts/search_profit_learned.py','scripts/run_coarse_tuning.py',
        'src/factor_repair/method_comparison.py','src/factor_repair/data_provider.py',
        'src/factor_repair/signal_evaluation.py','src/factor_repair/execution.py',
        'src/factor_repair/evaluation.py']]
    inputs=dict(sources=sources,data=history.provenance,candidates=method.candidates(),
        directions=directions,execution=asdict(settings),seed=7,
        development=['2022-01-01','2023-12-31'],refit_months=3)
    fingerprint=signature(inputs)
    save(output/'search_protocol.json',dict(inputs=inputs,fingerprint=fingerprint,
        selection='maximum development net compounded return; candidate order breaks exact ties',
        interpretation='chronological predictions on a candidate-selection period; selected return is not an unbiased out-of-sample estimate'))
    rows=[]
    for index,params in enumerate(method.candidates()):
        key=signature(dict(fingerprint=fingerprint,params=params))[:16];folder=output/'search'/key;folder.mkdir(parents=True,exist_ok=True)
        completed=folder/'result.json'
        if completed.exists():
            record=json.loads(completed.read_text())
            if record.get('fingerprint')==fingerprint and record.get('params')==params and record.get('files') and all(
                (folder/name).exists() and file_record(folder/name,ROOT)['sha256']==digest
                for name,digest in record['files'].items()):
                rows.append(record);print('Reuse',params,flush=True);continue
        started=time.monotonic();pieces=[];records=[]
        for quarter in pd.period_range('2022Q1','2023Q4',freq='Q'):
            cutoff=quarter.start_time;part=data.observations[data.observations.date.between(cutoff,quarter.end_time)].reset_index(drop=True)
            dest=folder/str(quarter);dest.mkdir(exist_ok=True)
            model=method.fit(history,cutoff=cutoff,factors=factors,directions=directions,params=params,output=dest,seed=7)
            pieces.append(method.predict(model,part,factors=factors,directions=directions,history=history))
            records.extend(model.get('adaptation_records',[]))
        signals=pd.concat(pieces,ignore_index=True)
        result=evaluate_signals(data.execution,{'candidate':signals},settings,outcomes=data.outcomes,settled_through='2023-12-31',prediction_diagnostics=False)
        result.daily.to_csv(folder/'daily.csv',index=False)
        save(folder/'decisions.json',records)
        files={name:file_record(folder/name,ROOT)['sha256'] for name in ['daily.csv','decisions.json']}
        row=dict(params=params,key=key,performance=result.performance.iloc[0].to_dict(),
            fingerprint=fingerprint,files=files,seconds=time.monotonic()-started)
        rows.append(row);save(completed,row);pd.DataFrame(rows).to_csv(output/'candidates.csv',index=False)
        print('Complete',params,'net CAGR',row['performance']['annual_return'],'seconds',round(row['seconds']),flush=True)
    chosen=max(rows,key=lambda r:r['performance']['net_total_return'])
    save(output/'selection.json',dict(complete=True,selected=chosen,rows=rows,source=sources,
        objective='continuous chronological development net compounded return 2022--2023',
        fingerprint=fingerprint,inputs=inputs))
    print('SELECTED',chosen,flush=True)


if __name__=='__main__':main()
