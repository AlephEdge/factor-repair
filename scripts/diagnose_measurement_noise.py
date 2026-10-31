#!/usr/bin/env python3
"""Small noise-strength and cross-channel diagnostics; never changes a method."""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import argparse
from contextlib import redirect_stdout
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
from factor_repair.coarse_tuning import fit_candidate, recent_training
from factor_repair.data_provider import DataProvider,file_record
from factor_repair.method_comparison import subset,native_signals
from factor_repair.methods import measurement_recovery as n2n
from factor_repair.signal_evaluation import ExecutionSettings,evaluate_signals
from scripts.run_coarse_tuning import save,valid_data,measurement

SIGMAS=(0.,.03,.1,.3,.6,1.)
SEEDS=(7,17,27)


def linear_maps(reference,sigma):
    """Population linear Noise2Noise optima estimated from training moments.

    Independent noises have zero cross-covariance, so W=C(C+sigma²I)^-1.
    The diagonal control cannot consult any other factor.
    """
    reference=np.asarray(reference,dtype=float)
    mean=reference.mean(axis=0);x=reference-mean
    covariance=x.T@x/len(x)
    eigenvalue,eigenvector=np.linalg.eigh(covariance)
    eigenvalue=np.maximum(eigenvalue,0.)
    weights=np.divide(eigenvalue,eigenvalue+sigma*sigma,
        out=np.zeros_like(eigenvalue),where=(eigenvalue+sigma*sigma)>1e-12)
    joint=(eigenvector*weights)@eigenvector.T
    variance=np.diag(covariance)
    diagonal=np.divide(variance,variance+sigma*sigma,out=np.zeros_like(variance),where=variance+sigma*sigma>1e-12)
    return mean,diagonal,joint


def reconstruction(reference,inputs,network,linear):
    mean,diagonal,joint=linear
    estimates={'identity':inputs,'own_factor_linear':mean+(inputs-mean)*diagonal,
        'joint_linear':mean+(inputs-mean)@joint,
        'joint_network':n2n._network_values(network,inputs.astype('float32'))}
    return {name:float(np.mean((value-reference)**2)) for name,value in estimates.items()}


def dependencies(model,frame,directions,seed=909):
    """Keep each target channel, jointly shuffle only other inputs within date.

    This probes predictive dependence under a deliberate off-manifold
    perturbation. It is not a causal attribution or a discovered clustering.
    """
    channels=list(model.modeled_factors);z=n2n._values(frame,channels,directions)
    rng=np.random.default_rng(seed);order=np.arange(len(frame))
    for indices in frame.groupby('date',sort=True).indices.values():
        order[indices]=rng.permutation(indices)
    if (order==np.arange(len(frame))).all():raise ValueError('Need multiple sampled stocks per date')
    rows=[]
    noise=rng.normal(0,.3,z.shape).astype('float32')
    for test_sigma in [0.,.3]:
        x=z+noise*(test_sigma/.3)
        original=n2n._network_values(model.network,x)
        for j,factor in enumerate(channels):
            perturbed=x[order].copy();perturbed[:,j]=x[:,j]
            estimate=n2n._network_values(model.network,perturbed)[:,j]
            before=float(np.mean((original[:,j]-z[:,j])**2));after=float(np.mean((estimate-z[:,j])**2))
            rows.append(dict(factor=factor,test_sigma=test_sigma,mse=before,mse_other_channels_shuffled=after,
                other_channel_mse_increase=after-before,output_change_rms=float(np.sqrt(np.mean((estimate-original[:,j])**2))),
                rows=len(frame),shuffled_fraction=float(np.mean(order!=np.arange(len(order))))))
    return pd.DataFrame(rows)


def find_existing(parameters,seed):
    if seed!=7:return None
    for path in (ROOT/'runs/coarse_tuning/search/measurement_recovery').glob('*/result.json'):
        record=json.loads(path.read_text())
        if record.get('eligible',True) and record['parameters']==parameters:
            checkpoint=ROOT/record['model']
            if file_record(checkpoint,ROOT)['sha256']!=record['model_sha256']:raise ValueError('Changed source checkpoint')
            return checkpoint
    return None


def run(output):
    started=time.monotonic();output.mkdir(parents=True,exist_ok=True)
    provider=DataProvider(ROOT)
    plan=json.loads((ROOT/'configs/coarse_tuning.json').read_text())
    source_plan=json.loads((ROOT/plan['source']).read_text())
    selected=json.loads((ROOT/'runs/coarse_tuning/selection.json').read_text())['measurement_recovery']
    parameters=dict(selected['parameters'])
    history=provider.load('nasdaq100',start='2019-01-01',end='2024-12-31')
    train=subset(history,*source_plan['train']);validation=subset(history,*plan['selection_period'])
    validation_data=valid_data(history,plan['selection_period'])
    settings=ExecutionSettings.from_plan(provider.plan,'nasdaq100')
    train.provenance['execution_settings']=asdict(settings);validation.provenance['execution_settings']=asdict(settings)
    factors=list(provider.factors);directions=json.loads((ROOT/source_plan['directions']).read_text())['directions']
    modeled=[f for f in factors if f not in n2n.PASSTHROUGH_FACTORS]
    training_frame=n2n._eligible_period(recent_training(train,parameters['lookback_months']),factors,None,None)
    training_reference=n2n._values(training_frame,modeled,directions)
    held=n2n._sample(n2n._eligible_period(history,factors,'2024-01-01','2024-12-31'),5000,909)
    reference=n2n._values(held,modeled,directions)
    fixed_noise=np.random.default_rng(909).normal(0,.3,reference.shape).astype('float32')
    inputs=dict(parameters=parameters,sigmas=SIGMAS,seeds=SEEDS,training=history.provenance,
        diagnostic_period=['2024-01-01','2024-12-31'],diagnostic_market='nasdaq100',diagnostic_rows=len(held),
        validation_period=plan['selection_period'],noise_in_factor_rank_units=True,
        sources=[file_record(ROOT/name,ROOT) for name in ['scripts/diagnose_measurement_noise.py',
            'src/factor_repair/methods/measurement_recovery.py','src/factor_repair/coarse_tuning.py',
            'src/factor_repair/signal_evaluation.py','src/factor_repair/execution.py']])
    fingerprint=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    save(output/'protocol.json',dict(complete=False,inputs=inputs,fingerprint=fingerprint,
        no_new_method_selection=True,limitations='diagnostic year already used during development; 2023 financial returns are validation; linear controls use estimated training covariance and known artificial-noise variance, not a latent financial truth'))
    native=native_signals(validation_data.observations,factors,directions)
    baselines={frequency:measurement(validation_data,{'original':native},settings,'2023-12-31',frequency).performance.iloc[0].to_dict() for frequency in ['daily','monthly']}
    save(output/'original_validation.json',baselines)
    reconstruction_rows=[];performance_rows=[];models={}
    for sigma in SIGMAS:
        linear=linear_maps(training_reference,sigma)
        for seed in SEEDS:
            p=dict(parameters,noise_sigma=sigma);folder=output/f'sigma{sigma:g}_seed{seed}';folder.mkdir(exist_ok=True)
            done=folder/'diagnostics.json'
            checkpoint=folder/'model.pkl'
            if done.exists():
                old=json.loads(done.read_text())
                if old['fingerprint']==fingerprint and file_record(checkpoint,ROOT)['sha256']==old['model_sha256']:
                    reconstruction_rows.extend(old['reconstruction']);performance_rows.extend(old['performance'])
                    if seed==7:models[sigma]=checkpoint
                    print(f'Reuse noise={sigma}, seed={seed}',flush=True);continue
            existing=find_existing(p,seed)
            if existing:
                with existing.open('rb') as stream:model=pickle.load(stream)
            else:
                with (folder/'fit.log').open('w') as log,redirect_stdout(log):
                    model=fit_candidate('measurement_recovery',p,train,validation,factors,directions,folder,seed)
            with checkpoint.open('wb') as stream:pickle.dump(model,stream)
            rows=[]
            for test_sigma,x in [(0.,reference),(.3,reference+fixed_noise)]:
                scores=reconstruction(reference,x,model.network,linear)
                rows.extend(dict(train_sigma=sigma,seed=seed,test_sigma=test_sigma,estimator=name,mse=mse) for name,mse in scores.items())
            table=n2n.predict(model,validation_data.observations,factors=factors,directions=directions)
            performance=[]
            for frequency in ['daily','monthly']:
                result=measurement(validation_data,{'network':table},settings,'2023-12-31',frequency)
                row=result.performance.iloc[0].to_dict()
                row.update(train_sigma=sigma,seed=seed,frequency=frequency,
                    annual_gain_pp=100*(row['annual_return']-baselines[frequency]['annual_return']))
                performance.append(row)
            record=dict(fingerprint=fingerprint,model_sha256=file_record(checkpoint,ROOT)['sha256'],
                source_checkpoint=str(existing.relative_to(ROOT)) if existing else None,reconstruction=rows,performance=performance)
            save(done,record);reconstruction_rows.extend(rows);performance_rows.extend(performance)
            if seed==7:models[sigma]=checkpoint
            print(f'Noise={sigma:g}, seed={seed}, clean MSE={rows[3]["mse"]:.5f}, elapsed={time.monotonic()-started:.1f}s',flush=True)
    pd.DataFrame(reconstruction_rows).to_csv(output/'reconstruction.csv',index=False)
    pd.DataFrame(performance_rows).to_csv(output/'validation_performance.csv',index=False)
    dependency_rows=[];market_records={}
    # Only probe the existing chosen sigma: no search over test relationships.
    with models[.3].open('rb') as stream:model=pickle.load(stream)
    for market in provider.plan['markets']:
        data=history if market=='nasdaq100' else provider.load(market,start='2024-01-01',end='2024-12-31')
        eligible=n2n._eligible_period(data,factors,'2024-01-01','2024-12-31')
        frame=n2n._sample(eligible,2048,909)
        part=dependencies(model,frame,directions);part['market']=market;dependency_rows.append(part)
        market_records[market]=dict(data=data.provenance,rows=len(frame))
        print(f'Cross-channel diagnostic {market}',flush=True)
    pd.concat(dependency_rows,ignore_index=True).to_csv(output/'dependencies.csv',index=False)
    correlation=pd.DataFrame(training_reference,columns=modeled).corr()
    pairs=[]
    for i,a in enumerate(modeled):
        for b in modeled[i+1:]:pairs.append(dict(first=a,second=b,correlation=correlation.loc[a,b]))
    pd.DataFrame(pairs).to_csv(output/'training_correlations.csv',index=False)
    save(output/'protocol.json',dict(complete=True,inputs=inputs,fingerprint=fingerprint,
        market_diagnostics=market_records,no_new_method_selection=True,
        dependence='same-date joint shuffle of all other channels, target input unchanged; off-manifold dependence diagnostic, not causal or clustering evidence',
        seconds=time.monotonic()-started))
    report(output)


def training_length(output):
    """Check convergence without choosing a new method on diagnostic returns."""
    base=json.loads((output/'protocol.json').read_text())
    parameters=base['inputs']['parameters'];provider=DataProvider(ROOT)
    history=provider.load('nasdaq100',start='2019-01-01',end='2024-12-31')
    train=subset(history,'2019-01-01','2022-12-31');validation=subset(history,'2023-01-01','2023-12-31')
    data=valid_data(history,['2023-01-01','2023-12-31'])
    settings=ExecutionSettings.from_plan(provider.plan,'nasdaq100')
    train.provenance['execution_settings']=asdict(settings);validation.provenance['execution_settings']=asdict(settings)
    factors=list(provider.factors)
    directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    modeled=[f for f in factors if f not in n2n.PASSTHROUGH_FACTORS]
    held=n2n._sample(n2n._eligible_period(history,factors,'2024-01-01','2024-12-31'),5000,909)
    z=n2n._values(held,modeled,directions)
    noisy=z+np.random.default_rng(909).normal(0,.3,z.shape).astype('float32')
    baseline=json.loads((output/'original_validation.json').read_text());rows=[]
    for sigma in [0.,.3]:
        for epochs in [20,100,300]:
            folder=output/f'length_sigma{sigma:g}_epochs{epochs}';folder.mkdir(exist_ok=True)
            p=dict(parameters,noise_sigma=sigma,max_epochs=epochs)
            if epochs==20:
                checkpoint=output/f'sigma{sigma:g}_seed7/model.pkl'
                with checkpoint.open('rb') as stream:model=pickle.load(stream)
            else:
                with (folder/'fit.log').open('w') as log,redirect_stdout(log):
                    model=fit_candidate('measurement_recovery',p,train,validation,factors,directions,folder,7)
                checkpoint=folder/'model.pkl'
                with checkpoint.open('wb') as stream:pickle.dump(model,stream)
            clean_estimate=n2n._network_values(model.network,z)
            noisy_estimate=n2n._network_values(model.network,noisy)
            row=dict(train_sigma=sigma,max_epochs=epochs,epochs_run=model.settings['epochs_run'],
                best_epoch=model.settings['best_epoch'],
                clean_mse=float(np.mean((clean_estimate-z)**2)),
                noisy_mse=float(np.mean((noisy_estimate-z)**2)),
                checkpoint=file_record(checkpoint,ROOT),seed=7)
            table=n2n.predict(model,data.observations,factors=factors,directions=directions)
            for frequency in ['daily','monthly']:
                result=measurement(data,{'network':table},settings,'2023-12-31',frequency)
                row[frequency+'_annual_gain_pp']=100*(result.performance.iloc[0].annual_return-baseline[frequency]['annual_return'])
            rows.append(row)
            print(f'Convergence noise={sigma}, max_epochs={epochs}, actual={row["epochs_run"]}, clean={row["clean_mse"]:.5f}, noisy={row["noisy_mse"]:.5f}',flush=True)
    table=pd.DataFrame([{k:v for k,v in row.items() if k!='checkpoint'} for row in rows])
    table.to_csv(output/'training_length.csv',index=False)
    save(output/'training_length_protocol.json',dict(source=file_record(Path(__file__).resolve(),ROOT),
        base_protocol=file_record(output/'protocol.json',ROOT),parameters=parameters,
        seeds=[7],noise_strengths=[0,.3],epoch_limits=[20,100,300],models=rows,no_new_method_selection=True))
    report(output)


def report(output):
    table=pd.read_csv(output/'validation_performance.csv')
    print(table.groupby(['train_sigma','frequency']).annual_gain_pp.agg(['mean','std']).to_string(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/measurement_noise')
    parser.add_argument('--training-length',action='store_true')
    args=parser.parse_args()
    if args.training_length:training_length(args.output)
    else:run(args.output)
