#!/usr/bin/env python3
"""Explicit LOOKAHEAD capacity diagnostic, never a causal strategy result.

Every quarter branches all five immutable choices from the SAME actual prefix.
Compare one shared market choice with a separate hindsight choice per factor.
Greedy quarter-wise hindsight is not a mathematical global upper bound: end
holdings affect later quarters. Future-informed paths must never enter selectors.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
import pandas as pd
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios,long_only_portfolio
from factor_repair.sources import save_json
from gp_repair.event_repair import CANDIDATES
from scripts.run_event_trigger_repair import multiplier
from scripts.run_unified_study import configuration,load,input_fingerprint,account_performance,compound
from scripts.run_repair_ablations import same_returns
from scripts.analysis.evaluate_typed_repair_gp import make_quarter_view,ACCOUNT_COLUMNS
from scripts.report_repair_ablations import table

OUT=ROOT/'runs/repair_capacity'
CHOICES=('original',*CANDIDATES)


def per_factor_choices(terminal_states,n_factors):
    nav=np.asarray([s['cash']+sum(s['positions'].values()) for s in terminal_states]).reshape(-1,n_factors)
    if not np.isfinite(nav).all() or (nav<=0).any():raise ValueError('invalid candidate terminal NAV')
    # Each column shares one pre-trade starting NAV. Ranking terminal NAV within
    # a factor is therefore exactly ranking that factor's candidate return.
    return nav.argmax(axis=0)


def assert_states(actual,expected):
    for a,b in zip(actual,expected):
        np.testing.assert_allclose(a['cash'],b['cash'],rtol=1e-10,atol=1e-12)
        assert a['positions'].keys()==b['positions'].keys()
        np.testing.assert_allclose(list(a['positions'].values()),list(b['positions'].values()),rtol=1e-10,atol=1e-12)


def run_market(plan,market,directions,resume):
    dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
    main=ROOT/'runs/unified_six_markets'/market
    fingerprint=input_fingerprint(plan,market,directions)
    frozen=json.loads((main/'protocol.json').read_text())
    if fingerprint!=frozen['input_fingerprint']:raise ValueError('main replay stale')
    source=Path(__file__).read_bytes()+(ROOT/'scripts/run_event_trigger_repair.py').read_bytes()+(ROOT/'gp_repair/event_repair.py').read_bytes()
    signature=hashlib.sha256(fingerprint.encode()+source).hexdigest()
    done=dest/'protocol.json'
    if resume and done.exists() and json.loads(done.read_text()).get('signature')==signature:
        print('Already complete',market,flush=True);return
    cfg=configuration(plan,market)
    if json.loads(json.dumps(asdict(cfg)))!=frozen['config']:raise ValueError('config mismatch')
    frame=load(plan,market,cfg)
    frame=frame[frame.date.between(plan['markets'][market]['start'],plan['end']) & (frame.label_end<=pd.Timestamp(plan['end']))].reset_index(drop=True)
    ev=Evaluator(Panel(frame,{'all':frame},{},{}),cfg);ev.set_factor_directions(directions)
    env=ev.env('all');factors=list(cfg.factors);n=len(factors)
    states={p:None for p in ['original','oracle_shared','oracle_per_factor']}
    sample_states=None;parts=[];sample_parts=[];decisions=[];branches=[]
    quarters=frame.date.dt.to_period('Q').astype(str).to_numpy()
    for quarter in sorted(set(quarters)):
        view=make_quarter_view(frame,quarter,quarters)
        e={k:v[view.full_mask] for k,v in env.items()}
        base=np.asarray([e[f] for f in factors])
        mult=[multiplier(p,e) for p in CHOICES]
        control=average_long_only_portfolios(view.full_frame,base,cfg,initial_states=states['original'],return_terminal_states=True)
        states['original']=control.attrs['terminal_states']
        d=control[list(ACCOUNT_COLUMNS)].reset_index();d['policy']='original';parts.append(d)
        for policy in ['oracle_shared','oracle_per_factor']:
            prefix=states[policy]
            accounts=[];terminal=[]
            for j,candidate in enumerate(CHOICES):
                a=average_long_only_portfolios(view.full_frame,base*mult[j],cfg,initial_states=prefix,return_terminal_states=True)
                accounts.append(a);terminal.extend(a.attrs['terminal_states'])
                branches.append(dict(market=market,quarter=quarter,policy=policy,candidate=candidate,
                                     future_quarter_return=compound(a.net_return),uses_future=True))
            if policy=='oracle_shared':
                chosen=int(np.argmax([compound(a.net_return) for a in accounts]))
                account=accounts[chosen]
                states[policy]=account.attrs['terminal_states']
                decisions.extend(dict(market=market,quarter=quarter,policy=policy,factor=f,candidate=CHOICES[chosen],uses_future=True) for f in factors)
            else:
                chosen=per_factor_choices(terminal,n)
                signal=np.asarray([base[i]*mult[j] for i,j in enumerate(chosen)])
                account=average_long_only_portfolios(view.full_frame,signal,cfg,initial_states=prefix,return_terminal_states=True)
                expected=[terminal[int(j)*n+i] for i,j in enumerate(chosen)]
                assert_states(account.attrs['terminal_states'],expected)
                states[policy]=account.attrs['terminal_states']
                sample=average_long_only_portfolios(view.full_frame,signal[[0,-1]],cfg,initial_states=sample_states,return_terminal_states=True)
                sample_states=sample.attrs['terminal_states'];sample_parts.append(sample.reset_index())
                decisions.extend(dict(market=market,quarter=quarter,policy=policy,factor=f,candidate=CHOICES[int(j)],uses_future=True) for f,j in zip(factors,chosen))
            d=account[list(ACCOUNT_COLUMNS)].reset_index();d['policy']=policy;parts.append(d)
        print('LOOKAHEAD capacity',market,quarter,flush=True)
    daily=pd.concat(parts,ignore_index=True)
    reference=pd.read_csv(main/'daily.csv');reference.date=pd.to_datetime(reference.date.str[:10])
    same_returns(daily[daily.policy=='original'],reference[reference.policy=='original'],market+'/original')
    decisions=pd.DataFrame(decisions)
    scalar=[]
    row_quarters=pd.Series(quarters)
    for f in [factors[0],factors[-1]]:
        chosen=decisions[(decisions.policy=='oracle_per_factor')&(decisions.factor==f)].set_index('quarter').candidate
        row_choice=row_quarters.map(chosen).to_numpy()
        signal=env[f].copy()
        for candidate in CANDIDATES:
            mask=row_choice==candidate
            if mask.any():signal[mask]*=multiplier(candidate,env)[mask]
        scalar.append(long_only_portfolio(frame,signal,cfg).reset_index())
    audit=scalar[0].copy();audit.net_return=(scalar[0].net_return+scalar[1].net_return)/2
    same_returns(pd.concat(sample_parts,ignore_index=True),audit,market+'/per_factor_independent_two_factor')
    b=reference[reference.policy=='market_state'].copy();b['policy']='quarterly_B'
    daily=pd.concat([daily,b],ignore_index=True);daily['market']=market
    daily['quarter']=pd.to_datetime(daily.date).dt.to_period('Q').astype(str)
    daily.to_csv(dest/'daily_LOOKAHEAD.csv',index=False)
    decisions.to_csv(dest/'decisions_LOOKAHEAD.csv',index=False)
    pd.DataFrame(branches).to_csv(dest/'branches_LOOKAHEAD.csv',index=False)
    perf=pd.DataFrame([dict(market=market,policy=p,uses_future=p.startswith('oracle'),**account_performance(g.sort_values('date'))) for p,g in daily.groupby('policy')])
    perf.to_csv(dest/'performance_LOOKAHEAD.csv',index=False)
    q=daily.groupby(['market','policy','quarter'],as_index=False).agg(return_=('net_return',compound));q.to_csv(dest/'quarterly_LOOKAHEAD.csv',index=False)
    save_json(done,dict(status='complete',signature=signature,input_fingerprint=fingerprint,
        type='NON_CAUSAL_LOOKAHEAD_CAPACITY_ONLY',choices=CHOICES,
        hindsight_frequency='quarterly',factor_count=n,greedy_not_global_upper_bound=True,
        shared_choice='max realised equal-weight daily-account quarter return from own common prefix',
        per_factor_choice='max realised terminal NAV within each factor from own common prefix',
        terminal_states_verified='all factors, every quarter, chosen branch vs mixed replay',
        independent_audit=[factors[0],factors[-1]],original_replay_verified=True,
        main_results_untouched=True,causal_strategy_claim=False))
    print('COMPLETE CAPACITY',market,flush=True)


def report():
    markets=[m for m in ['sp500','nasdaq100','csi300','star50','sse50','csi1000'] if (OUT/m/'protocol.json').exists()]
    if not markets:return
    perf=pd.concat([pd.read_csv(OUT/m/'performance_LOOKAHEAD.csv') for m in markets],ignore_index=True)
    perf.to_csv(OUT/'performance_LOOKAHEAD.csv',index=False)
    a=perf.pivot(index='market',columns='policy',values='annual_return')*100
    lines=['# 修复空间的前视潜力诊断','',
        '以下oracle使用了当季未来收益，是事后诊断，不能部署、不能作为方法收益、不能作为因果验证。它也不是整个回测期间的数学最优上界：逐季贪心会影响下一季度持仓。','',
        '这里只用原始A和四种50%增强，没有增加公式复杂度。共享选择每季为整个市场选一种；逐因子选择每季为每个因子单独选。所有候选从该策略自己的同一实际持仓、现金出发，选择后连续持有，计入真实买卖费用，没有拼接不同影子账户的收益。','',
        '统一41个因子账户等权、2020年至2026年5月，科创50从发布后开始。年化收益与增益单位分别为%和百分点。','']
    lines+=table(['市场','原始A','已有季度B','前视·共享选择','前视·逐因子选择','逐因子−A','逐因子−B'],[[m,*[f'{a.loc[m,p]:.3f}' for p in ['original','quarterly_B','oracle_shared','oracle_per_factor']],f'{a.loc[m,"oracle_per_factor"]-a.loc[m,"original"]:+.3f}',f'{a.loc[m,"oracle_per_factor"]-a.loc[m,"quarterly_B"]:+.3f}'] for m in markets])
    lines+=['','前视逐因子结果只说明事后可挑出的机会有多大，不说明能用历史信息提前识别这些机会。多选一个维度本身也会增加事后挑选收益；若后续无法预测，收益就无法实现。主结果、提案和幻灯片均未替换。','',
        'A全期日收益核对主实验；逐因子每季所选候选的全部末端持仓、现金与混合重放逐一核对，首尾两个因子另作全期独立标量重放。']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markets',nargs='+');parser.add_argument('--resume',action='store_true');parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.report_only:report();return
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text());directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    markets=args.markets or list(plan['markets'])
    if set(markets)-set(plan['markets']):parser.error('unknown market')
    for m in markets:run_market(plan,m,directions,args.resume)
    report()

if __name__=='__main__':main()
