#!/usr/bin/env python3
"""B_new: replace the single-condition C0 with a volatility/liquidity blend.

C0 = C1*v^2/(v^2+l^2) + C2*l^2/(v^2+l^2), where C1 and C2 are 0/1 volatility and
liquidity conditions and v, l the cross-sectional volatility and liquidity ranks.
Only B_new = A*(1 + 0.5*C0) is replayed (no GP). Outputs go to their own
directory, so the original run and results/ stay untouched and comparable.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.sources import save_json
from scripts import run_unified_study as study
from scripts.analysis.evaluate_market_specific_operations import compound
from scripts.analysis.evaluate_online_policy_portfolio import continuous_accounts,performance as account_performance

POLICIES=['original','B_new']
# (C1 on volatility, C2 on liquidity); gt = above the cross-sectional median, lt = below.
BLEND_CANDIDATES={'blend_vol_high_liq_high':('gt','gt'),'blend_vol_high_liq_low':('gt','lt'),
                  'blend_vol_low_liq_high':('lt','gt'),'blend_vol_low_liq_low':('lt','lt')}

def blend_expression(factor,candidate,expression=''):
    """A lone satisfied condition earns only its squared-rank share of the 0.5 boost."""
    if candidate=='original':return factor
    if candidate not in BLEND_CANDIDATES:return expression
    vol,liq=BLEND_CANDIDATES[candidate]
    # Protected division makes v = l = 0 contribute 0, never NaN.
    norm='(volatility * volatility + liquidity * liquidity)'
    c0=(f'{vol}(volatility, 0) * volatility * volatility / {norm}'
        f' + {liq}(liquidity, 0) * liquidity * liquidity / {norm}')
    return f'({factor}) * (1 + 0.5 * ({c0}))'

@contextmanager
def blend_candidates():
    """Reuse the shadow accounts and the two-quarter rule with only the blend candidates."""
    saved=study.CANDIDATES,study.canonical_expression
    study.CANDIDATES,study.canonical_expression=list(BLEND_CANDIDATES),blend_expression
    try:yield
    finally:study.CANDIDATES,study.canonical_expression=saved

def input_fingerprint(plan,market,directions):
    digest=hashlib.sha256(study.input_fingerprint(plan,market,directions).encode())
    for file in [Path(__file__),ROOT/'scripts/analysis/evaluate_online_policy_portfolio.py']:
        digest.update(file.read_bytes())
    return digest.hexdigest()

def run_market(plan,market,directions,output,smoke=False,resume=False):
    dest=output/market;dest.mkdir(parents=True,exist_ok=True)
    fingerprint=input_fingerprint(plan,market,directions)
    saved=dest/'protocol.json'
    if resume and saved.exists() and json.loads(saved.read_text()).get('input_fingerprint')==fingerprint:
        print('Already complete:',market,flush=True);return
    print('Running B_new',market,flush=True)
    cfg=study.configuration(plan,market,1 if smoke else None)
    frame=study.load(plan,market,cfg)
    spec=plan['markets'][market]
    # Same history window and environment as run_unified_study.run_market.
    history_start=max('2019-01-01',spec['start'] if market=='star50' else '2019-01-01')
    history_frame=frame[frame.date.between(history_start,plan['end']) & (frame.label_end<=pd.Timestamp(plan['end']))].reset_index(drop=True)
    if smoke:
        last=pd.Timestamp(spec['start'])+pd.DateOffset(months=12)
        history_frame=history_frame[history_frame.date<last].reset_index(drop=True)
    evaluator=Evaluator(Panel(history_frame,{'continuous':history_frame},{},{}),cfg)
    evaluator.set_factor_directions(directions);environment=evaluator.env('continuous')
    with blend_candidates():
        history=study.candidate_evidence(history_frame,cfg,environment,dest)
        operations=study.choose_operations(history,str(pd.Period(spec['start'],freq='Q')))
    operations.to_csv(dest/'base_operations.csv',index=False)
    online_frame=history_frame.loc[history_frame.date>=pd.Timestamp(spec['start'])].reset_index(drop=True)
    decisions=pd.DataFrame([{'market':market,'quarter':row.quarter,'policy':'B_new','factor':f,'candidate':row.candidate,
        'expression':blend_expression(f,row.candidate)} for row in operations.itertuples(index=False) for f in cfg.factors])
    decisions.to_csv(dest/'decisions.csv',index=False)
    # The original B (market_state) is replayed by this same function.
    daily,factor_quarterly=continuous_accounts(online_frame,cfg,directions,decisions,market,POLICIES)
    daily['quarter']=pd.to_datetime(daily.date).dt.to_period('Q').astype(str)
    daily.to_csv(dest/'daily.csv',index=False)
    factor_quarterly.to_csv(dest/'factor_quarterly.csv',index=False)
    performance=pd.DataFrame([{'market':market,'policy':policy,**account_performance(part.sort_values('date'))} for policy,part in daily.groupby('policy')])
    performance.to_csv(dest/'performance.csv',index=False)
    q=daily.groupby(['market','policy','quarter'],as_index=False).agg(return_=('net_return',compound))
    original=q[q.policy=='original'][['quarter','return_']].rename(columns={'return_':'original_return'})
    q=q.merge(original,on='quarter');q['gain']=q.return_-q.original_return
    q['partial_quarter']=q.quarter.isin(['2026Q2']+(['2020Q3'] if market=='star50' else []))
    q.to_csv(dest/'quarterly.csv',index=False)
    save_json(dest/'protocol.json',{'status':'smoke' if smoke else 'completed','input_fingerprint':fingerprint,
        'market':market,'plan':plan,'config':asdict(cfg),'policy':'B_new',
        'c0':'C1*v^2/(v^2+l^2) + C2*l^2/(v^2+l^2); C1, C2 are 0/1 volatility and liquidity conditions',
        'candidates':{name:{'volatility':vol,'liquidity':liq} for name,(vol,liq) in BLEND_CANDIDATES.items()},
        'selection_rule':'last_two_completed_quarters','gp':'not run'})
    print(performance.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',default='configs/unified_benchmark.json')
    p.add_argument('--markets',nargs='+');p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true',help='skip complete markets only when data, code and directions match')
    args=p.parse_args();plan=json.loads((ROOT/args.plan).read_text())
    output=ROOT/'runs'/('unified_six_markets_b_new_smoke' if args.smoke else 'unified_six_markets_b_new')
    output.mkdir(parents=True,exist_ok=True)
    directions=study.freeze_directions(plan,output,1 if args.smoke else None)
    for market in args.markets or list(plan['markets']):run_market(plan,market,directions,output,args.smoke,args.resume)
    completed=[m for m in plan['markets'] if (output/m/'protocol.json').exists()]
    for name in ['performance','quarterly','daily','factor_quarterly']:
        pd.concat([pd.read_csv(output/m/f'{name}.csv') for m in completed],ignore_index=True).to_csv(output/f'{name}.csv',index=False)
    save_json(output/'manifest.json',{'requested_markets':list(plan['markets']),'policy':'B_new',
        'completed_markets':completed,'missing_markets':sorted(set(plan['markets'])-set(completed)),
        'status':'smoke' if args.smoke else ('all_replays_finished' if len(completed)==len(plan['markets']) else 'partial'),
        'plan_sha256':hashlib.sha256((ROOT/args.plan).read_bytes()).hexdigest()})

if __name__=='__main__':main()
