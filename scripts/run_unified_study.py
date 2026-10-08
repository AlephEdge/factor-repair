#!/usr/bin/env python3
"""Unified six-universe, continuous-account replay of A, B and residual GP."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from factor_repair.config import Config
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios
from factor_repair.expressions import evaluate
from factor_repair.sources import save_json
from gp_repair.residual_typed_gp import ResidualTypedSpace,ResidualTypedGPConfig
from scripts.analysis.evaluate_market_specific_operations import CANDIDATES,metrics,compound
from scripts.analysis.evaluate_online_policy_portfolio import continuous_accounts,canonical_expression,performance as account_performance
from scripts.analysis.evaluate_residual_typed_gp import run_country_online
from scripts.analysis.evaluate_typed_repair_gp import make_quarter_view

POLICIES=['original','market_state','residual_typed_gp']

def configuration(plan,market,factor_limit=None):
    values=json.loads((ROOT/'configs/factor_repair_us.json').read_text())['config']
    values['dynamic_conditions']=False
    values['internal_repair_operators']=[]
    values['population_size']=max(2,len(values['factors']))
    if factor_limit:values['factors']=dict(list(values['factors'].items())[:factor_limit])
    values['factor_formulas']={f:v for f,v in values.get('factor_formulas',{}).items() if f in values['factors']}
    values['topk']=int(np.ceil(plan['markets'][market]['size']*plan['top_fraction']))
    values['n_drop']=max(1,int(np.ceil(values['topk']*plan['daily_drop_fraction_of_holdings'])))
    values['buy_cost_bps']=plan['buy_cost_bps'];values['sell_cost_bps']=plan['sell_cost_bps']
    values['execution']='long_only'
    return Config(**values)

def load(plan,market,cfg):
    root=ROOT/plan['data_root']/'panels'/market
    paths=sorted(root.glob('panel-*.parquet'))
    if not paths:raise FileNotFoundError(f'{market}: build the panel first')
    frame=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
    return Panel.from_frame(frame,cfg,{'data_root':str(root)}).frame

def freeze_directions(plan,output,factor_limit):
    cfg=configuration(plan,'sp500',factor_limit);frame=load(plan,'sp500',cfg)
    start,end=plan['direction_calibration']
    frame=frame[frame.date.between(start,end)&(frame.label_end<=pd.Timestamp(end))].reset_index(drop=True)
    ev=Evaluator(Panel(frame,{'calibration':frame},{},{}),cfg)
    directions={}
    for factor in cfg.factors:
        positive=ev.economic_score(factor,'calibration')
        negative=ev.economic_score('0 - '+factor,'calibration')
        directions[factor]=1 if positive[cfg.risk_adjusted_metric]>=negative[cfg.risk_adjusted_metric] else -1
    save_json(output/'factor_directions.json',{'source':'sp500','period':[start,end],
        'metric':cfg.risk_adjusted_metric,'directions':directions})
    return directions

def candidate_evidence(frame,cfg,environment,output):
    """Fixed-operation shadows have continuous holdings, not quarterly resets."""
    rows=[];states={candidate:None for candidate in ['original',*CANDIDATES]}
    quarters=frame.date.dt.to_period('Q').astype(str).to_numpy()
    for quarter in sorted(set(quarters)):
        view=make_quarter_view(frame,quarter,quarters)
        env={name:value[view.full_mask] for name,value in environment.items()}
        for candidate in states:
            signals=np.array([evaluate(f if candidate=='original' else canonical_expression(f,candidate,''),env) for f in cfg.factors])
            account=average_long_only_portfolios(view.full_frame,signals,cfg,
                initial_states=states[candidate],return_terminal_states=True)
            states[candidate]=account.attrs['terminal_states']
            settled=account.loc[account.index<=view.settled_frame.date.max()]
            rows.append({'quarter':quarter,'candidate':candidate,'return':compound(settled.net_return),
                'max_label_end':str(view.max_settled_label_end.date()),
                'benchmark_return':compound(settled.benchmark_return)})
        print('shadow',output.name,quarter,flush=True)
        pd.DataFrame(rows).to_csv(output/'candidate_history.csv',index=False)
    return pd.DataFrame(rows)

def choose_operations(history,country,evaluation_start):
    table=history.pivot(index='quarter',columns='candidate',values='return').sort_index()
    gains=table[CANDIDATES].sub(table.original,axis=0)
    bench=history[history.candidate=='original'].set_index('quarter').benchmark_return
    direction=bench.shift(1)>=0
    rows=[]
    for quarter in gains.index:
        if quarter<evaluation_start:continue
        past=gains.loc[gains.index<quarter]
        if country=='cn':
            evidence=past.tail(2);rule='last_two_completed_quarters'
            enough=len(evidence)==2
        else:
            matched=past.loc[direction.loc[past.index]==direction.loc[quarter]]
            evidence=matched if len(matched)>=3 else past
            rule='same_prior_market_direction' if len(matched)>=3 else 'all_completed_quarters'
            enough=len(evidence)>0 and quarter!=gains.index[0]
        scores=evidence.mean() if enough else pd.Series(0.,index=CANDIDATES)
        candidate=str(scores.idxmax()) if scores.max()>0 else 'original'
        used=list(evidence.index) if enough else []
        if any(q>=quarter for q in used):raise AssertionError('future selection evidence')
        rows.append({'quarter':quarter,'candidate':candidate,'predicted_gain':float(scores.max()),
            'selection_rule':rule,'evidence_quarters':'|'.join(used)})
    return pd.DataFrame(rows)

def input_fingerprint(plan,market,directions):
    digest=hashlib.sha256(json.dumps({'plan':plan,'directions':directions},sort_keys=True).encode())
    for file in [Path(__file__),ROOT/'src/factor_repair/research_data.py',ROOT/'src/factor_repair/execution.py',
                 ROOT/'scripts/analysis/evaluate_residual_typed_gp.py',ROOT/'gp_repair/residual_typed_gp.py',
                 *sorted((ROOT/plan['data_root']/'panels'/market).glob('*.parquet'))]:
        digest.update(file.name.encode())
        with file.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def run_market(plan,market,directions,output,smoke=False,resume=False):
    dest=output/market;dest.mkdir(parents=True,exist_ok=True)
    fingerprint=input_fingerprint(plan,market,directions)
    saved=dest/'protocol.json'
    if resume and saved.exists() and json.loads(saved.read_text()).get('input_fingerprint')==fingerprint:
        print('Already complete:',market,flush=True);return
    print('Running unified',market,flush=True)
    cfg=configuration(plan,market,1 if smoke else None)
    frame=load(plan,market,cfg)
    spec=plan['markets'][market]
    # Historical shadows start only after membership actually exists.
    history_start=max('2019-01-01',spec['start'] if market=='star50' else '2019-01-01')
    history_frame=frame[frame.date.between(history_start,plan['end']) & (frame.label_end<=pd.Timestamp(plan['end']))].reset_index(drop=True)
    if smoke:
        last=pd.Timestamp(spec['start'])+pd.DateOffset(months=12)
        history_frame=history_frame[history_frame.date<last].reset_index(drop=True)
    evaluator=Evaluator(Panel(history_frame,{'continuous':history_frame},{},{}),cfg)
    evaluator.set_factor_directions(directions);environment=evaluator.env('continuous')
    history=candidate_evidence(history_frame,cfg,environment,dest)
    operations=choose_operations(history,spec['country'],str(pd.Period(spec['start'],freq='Q')))
    operations.to_csv(dest/'base_operations.csv',index=False)
    first=pd.Timestamp(spec['start'])
    mask=history_frame.date>=first
    online_frame=history_frame.loc[mask].reset_index(drop=True)
    prepared={market:{'frame':online_frame,'environment':{k:v[mask] for k,v in environment.items()},
        'directions':directions,'views':{},'row_quarters':online_frame.date.dt.to_period('Q').astype(str).to_numpy()}}
    inputs={'markets':[market],'config':cfg}
    country='china' if spec['country']=='cn' else 'us'
    search_cfg=ResidualTypedGPConfig(population_size=6,generations=5,max_unique_evaluations=12,
        complexity_penalty_per_extra_node=.0001,min_raw_predicted_gain=.001,min_win_rate=2/3,seed=20260928)
    result=run_country_online(country,inputs,prepared,operations,dest,ResidualTypedSpace(),search_cfg)
    daily,factor_quarterly=continuous_accounts(online_frame,cfg,directions,result['decisions'],market,POLICIES)
    # Scalar full-history replay independently verifies the batched GP state path.
    actual=result['online_daily'].set_index('date').net_return
    replay=daily[daily.policy=='residual_typed_gp'].set_index('date').net_return
    if list(actual.index)!=list(replay.index) or not np.allclose(actual,replay,rtol=1e-10,atol=1e-12):
        raise AssertionError(f'{market}: independent GP replay mismatch')
    daily['country']=country;daily['quarter']=pd.to_datetime(daily.date).dt.to_period('Q').astype(str)
    daily.to_csv(dest/'daily.csv',index=False)
    factor_quarterly.to_csv(dest/'factor_quarterly.csv',index=False)
    for name,table in result.items():table.to_csv(dest/f'{name}.csv',index=False)
    performance=pd.DataFrame([{'market':market,'policy':policy,**account_performance(part.sort_values('date'))} for policy,part in daily.groupby('policy')])
    performance.to_csv(dest/'performance.csv',index=False)
    q=daily.groupby(['market','policy','quarter'],as_index=False).agg(return_=('net_return',compound))
    original=q[q.policy=='original'][['quarter','return_']].rename(columns={'return_':'original_return'})
    q=q.merge(original,on='quarter');q['gain']=q.return_-q.original_return
    q['partial_quarter']=q.quarter.isin(['2026Q2']+(['2020Q3'] if market=='star50' else []))
    q.to_csv(dest/'quarterly.csv',index=False)
    quality=json.loads((ROOT/plan['data_root']/'panels'/market/'quality.json').read_text())
    save_json(dest/'protocol.json',{'status':'smoke' if smoke else 'completed_with_data_limitations',
        'input_fingerprint':fingerprint,
        'market':market,'plan':plan,'config':asdict(cfg),'gp_config':asdict(search_cfg),
        'base_selection_unit':'one market, all factor sleeves equally weighted',
        'direction_source':'sp500 2018, frozen before 2020 for every market',
        'quality':quality,'continuous_replay_verified':True})
    print(performance.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',default='configs/unified_benchmark.json')
    p.add_argument('--markets',nargs='+');p.add_argument('--smoke',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--resume',action='store_true',help='skip complete markets only when data, code and directions match')
    args=p.parse_args();plan=json.loads((ROOT/args.plan).read_text())
    output=ROOT/'runs'/('unified_six_markets_smoke' if args.smoke else 'unified_six_markets')
    output.mkdir(parents=True,exist_ok=True)
    markets=args.markets or list(plan['markets'])
    if args.check:
        for market in plan['markets']:
            path=ROOT/plan['data_root']/'panels'/market/'quality.json'
            print(market,'ready' if path.exists() else 'missing panel')
        return
    directions=freeze_directions(plan,output,1 if args.smoke else None)
    for market in markets:run_market(plan,market,directions,output,args.smoke,args.resume)
    completed=[m for m in plan['markets'] if (output/m/'protocol.json').exists()]
    for name in ['performance','quarterly','daily','factor_quarterly']:
        pd.concat([pd.read_csv(output/m/f'{name}.csv') for m in completed],ignore_index=True).to_csv(output/f'{name}.csv',index=False)
    save_json(output/'manifest.json',{'requested_markets':list(plan['markets']),
        'completed_markets':completed,'missing_markets':sorted(set(plan['markets'])-set(completed)),
        'status':'smoke' if args.smoke else ('all_replays_finished' if len(completed)==6 else 'partial'),
        'plan_sha256':hashlib.sha256((ROOT/args.plan).read_bytes()).hexdigest()})

if __name__=='__main__':main()
