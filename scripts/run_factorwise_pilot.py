#!/usr/bin/env python3
"""Small causal pilot: choose the same four repairs separately for each factor.

No oracle labels are read. Fixed shadow sleeves start in 2019 where available;
only settled prefixes of the last two completed quarters select the next formula.
"""
from __future__ import annotations
import argparse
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

OUT=ROOT/'runs/factorwise_pilot'
CHOICES=('original',*CANDIDATES)
POLICIES=('factorwise_quarterly','factorwise_sticky')


def nav(states,n):
    return np.ones(n) if states is None else np.asarray([s['cash']+sum(s['positions'].values()) for s in states])


def choose(labels,active,sticky=False):
    # labels: quarters x choices x factors. All choices share fixed-shadow
    # histories; each factor has its own economic meaning and own formula.
    if len(labels)<2:return np.asarray(active,int).copy()
    recent=np.asarray(labels[-2:])
    gain=recent-recent[:,[0],:]
    selected=gain.mean(axis=0).argmax(axis=0)
    if sticky:
        for i in range(len(active)):
            if not np.all(recent[:,selected[i],i]>recent[:,active[i],i]):selected[i]=active[i]
    return selected


def run_market(plan,market,directions,resume):
    dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
    main=ROOT/'runs/unified_six_markets'/market
    fingerprint=input_fingerprint(plan,market,directions)
    if fingerprint!=json.loads((main/'protocol.json').read_text())['input_fingerprint']:raise ValueError('stale main data')
    signature=hashlib.sha256(fingerprint.encode()+Path(__file__).read_bytes()+(ROOT/'scripts/run_event_trigger_repair.py').read_bytes()).hexdigest()
    done=dest/'protocol.json'
    if resume and done.exists() and json.loads(done.read_text())['signature']==signature:
        print('Already complete',market,flush=True);return
    cfg=configuration(plan,market);frame=load(plan,market,cfg)
    start=plan['markets'][market]['start'];history_start=start if market=='star50' else '2019-01-01'
    frame=frame[frame.date.between(history_start,plan['end'])&(frame.label_end<=pd.Timestamp(plan['end']))].reset_index(drop=True)
    ev=Evaluator(Panel(frame,{'all':frame},{},{}),cfg);ev.set_factor_directions(directions);env=ev.env('all')
    factors=list(cfg.factors);n=len(factors)
    shadow_states={p:None for p in CHOICES};actual_states={p:None for p in ['original',*POLICIES]}
    sample_states={p:None for p in POLICIES}
    active={p:np.zeros(n,int) for p in POLICIES}
    history=[];label_dates=[];parts=[];samples=[];decisions=[];shadow_rows=[]
    quarters=frame.date.dt.to_period('Q').astype(str).to_numpy()
    for quarter in sorted(set(quarters)):
        view=make_quarter_view(frame,quarter,quarters)
        e={k:v[view.full_mask] for k,v in env.items()};base=np.asarray([e[f] for f in factors]);multipliers=[multiplier(p,e) for p in CHOICES]
        if view.full_frame.date.max()>=pd.Timestamp(start):
            assert view.full_frame.date.min()>=pd.Timestamp(start)
            for policy in ['original',*POLICIES]:
                if policy=='original':signal=base
                else:
                    active[policy]=choose(history,active[policy],sticky=policy=='factorwise_sticky')
                    signal=np.asarray([base[i]*multipliers[j] for i,j in enumerate(active[policy])])
                    last_end=max(label_dates[-2:]) if len(label_dates)>=2 else pd.NaT
                    if pd.notna(last_end):assert last_end<view.full_frame.date.min()
                    for i,f in enumerate(factors):
                        decisions.append(dict(market=market,quarter=quarter,policy=policy,factor=f,
                            candidate=CHOICES[active[policy][i]],max_training_label_end=last_end,
                            evidence_quarters=min(2,len(history)),uses_future=False))
                account=average_long_only_portfolios(view.full_frame,signal,cfg,initial_states=actual_states[policy],return_terminal_states=True)
                actual_states[policy]=account.attrs['terminal_states']
                d=account[list(ACCOUNT_COLUMNS)].reset_index();d['policy']=policy;parts.append(d)
                if policy in POLICIES:
                    sample=average_long_only_portfolios(view.full_frame,signal[[0,-1]],cfg,initial_states=sample_states[policy],return_terminal_states=True)
                    sample_states[policy]=sample.attrs['terminal_states'];a=sample.reset_index();a['policy']=policy;samples.append(a)
        # Only after current decisions are frozen, compute this quarter's labels
        # for use in later quarters. Unsettled tail remains in the real shadows
        # but cannot contribute to the historical selection score.
        settled=view.full_frame.date<=view.settled_frame.date.max()
        qlabels=[]
        for j,candidate in enumerate(CHOICES):
            before=shadow_states[candidate];initial_nav=nav(before,n)
            signal=base*multipliers[j]
            prefix=average_long_only_portfolios(view.full_frame[settled].reset_index(drop=True),signal[:,settled.to_numpy()],cfg,initial_states=before,return_terminal_states=True)
            after=prefix.attrs['terminal_states'];returns=nav(after,n)/initial_nav-1;qlabels.append(returns)
            for i,f in enumerate(factors):shadow_rows.append(dict(quarter=quarter,candidate=candidate,factor=f,net_return=returns[i],max_label_end=view.max_settled_label_end))
            if (~settled).any():
                tail=average_long_only_portfolios(view.full_frame[~settled].reset_index(drop=True),signal[:,(~settled).to_numpy()],cfg,initial_states=after,return_terminal_states=True)
                after=tail.attrs['terminal_states']
            shadow_states[candidate]=after
        history.append(np.asarray(qlabels));label_dates.append(view.max_settled_label_end)
        print('CAUSAL factorwise',market,quarter,flush=True)
    daily=pd.concat(parts,ignore_index=True);decisions=pd.DataFrame(decisions)
    reference=pd.read_csv(main/'daily.csv');reference.date=pd.to_datetime(reference.date.str[:10])
    same_returns(daily[daily.policy=='original'],reference[reference.policy=='original'],market+'/original')
    online=frame.date>=pd.Timestamp(start);online_frame=frame[online].reset_index(drop=True)
    online_env={k:v[online.to_numpy()] for k,v in env.items()};online_quarters=pd.Series(online_frame.date.dt.to_period('Q').astype(str))
    for policy in POLICIES:
        accounts=[]
        for f in [factors[0],factors[-1]]:
            mapping=decisions[(decisions.policy==policy)&(decisions.factor==f)].set_index('quarter').candidate
            c=online_quarters.map(mapping).to_numpy();signal=online_env[f].copy()
            for candidate in CANDIDATES:
                mask=c==candidate
                if mask.any():signal[mask]*=multiplier(candidate,online_env)[mask]
            accounts.append(long_only_portfolio(online_frame,signal,cfg).reset_index())
        scalar=accounts[0].copy();scalar.net_return=(accounts[0].net_return+accounts[1].net_return)/2
        audit=pd.concat(samples,ignore_index=True);same_returns(audit[audit.policy==policy],scalar,market+'/'+policy+'/two_factor')
    b=reference[reference.policy=='market_state'].copy();b['policy']='quarterly_B'
    daily=pd.concat([daily,b],ignore_index=True);daily['market']=market
    daily.to_csv(dest/'daily.csv',index=False);decisions.to_csv(dest/'decisions.csv',index=False);pd.DataFrame(shadow_rows).to_csv(dest/'shadow_labels.csv',index=False)
    perf=pd.DataFrame([dict(market=market,policy=p,**account_performance(g.sort_values('date'))) for p,g in daily.groupby('policy')]);perf.to_csv(dest/'performance.csv',index=False)
    save_json(done,dict(status='complete',signature=signature,input_fingerprint=fingerprint,uses_future=False,
        selection_unit='each factor separately',selection='last two settled completed quarter prefixes',
        choices=CHOICES,policies=POLICIES,second_layer=False,oracle_data_read=False,
        original_replay_verified=True,independent_audit=[factors[0],factors[-1]],main_results_untouched=True))
    print('COMPLETE CAUSAL PILOT',market,flush=True)


def report():
    markets=[m for m in ['sse50','star50'] if (OUT/m/'protocol.json').exists()]
    if not markets:return
    perf=pd.concat([pd.read_csv(OUT/m/'performance.csv') for m in markets],ignore_index=True);perf.to_csv(OUT/'performance.csv',index=False)
    a=perf.pivot(index='market',columns='policy',values='annual_return')*100
    lines=['# 逐因子修复：只看过去的小规模对照','',
        '同样的原始A与四种固定50%增强，改为每个因子分别选择。普通版本按此前两个已结算季度的平均净收益改善选；保守版本还要求两个季度分别都胜过当前修复才换。没有读取前视诊断的选择或标签。','',
        '只有上证50、科创50两个小市场，属于开发试验，不能推广为六市场结果。年化收益单位为%。','']
    lines+=table(['市场','原始A','已有季度B','逐因子季度选择','逐因子保守切换'],[[m,*[f'{a.loc[m,p]:.3f}' for p in ['original','quarterly_B',*POLICIES]]] for m in markets])
    lines+=['','真实持仓、现金和买卖成本连续运行。选择在计算当季标签之前冻结，历史标签最晚结算日严格早于决策；A核对主实验，两个版本各用首尾两个因子另作全期独立重放。主结果和幻灯片未改。']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--markets',nargs='+',default=['sse50','star50']);p.add_argument('--resume',action='store_true');args=p.parse_args()
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text());directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    if set(args.markets)-set(plan['markets']):p.error('unknown market')
    for m in args.markets:run_market(plan,m,directions,args.resume)
    report()

if __name__=='__main__':main()
