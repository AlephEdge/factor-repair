#!/usr/bin/env python3
"""Compare predeclared event warnings for the four first-layer repairs only."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
import numpy as np
import pandas as pd
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios, long_only_portfolio
from factor_repair.sources import save_json
from gp_repair.event_repair import CANDIDATES, POLICIES, SPEC, schedules
from scripts.run_unified_study import configuration, load, input_fingerprint, account_performance, compound
from scripts.analysis.evaluate_typed_repair_gp import make_quarter_view, ACCOUNT_COLUMNS
from scripts.run_repair_ablations import same_returns
from scripts.report_repair_ablations import table, paired_quarter_summary

OUT = ROOT/'runs/event_trigger_repair'
AUDITS = ('quarterly_126','volatility_jump','factor_ic_decay','confirmed_warning')
NAMES = {'original':'原始A','quarterly_existing':'原季度B','quarterly_126':'季度更新·同窗口',
 'monthly_126':'月度更新·同窗口','volatility_jump':'波动突增','market_drawdown':'市场回撤',
 'trend_turn':'趋势转向','breadth_drop':'上涨宽度下降','style_shift':'风格结构变化',
 'factor_ic_decay':'因子IC转弱','repair_decay':'修复增益转弱','candidate_challenge':'其他修复占优',
 'any_warning':'任一类提示','confirmed_warning':'两类提示确认'}


def correlation(x, y):
    x = x-np.mean(x, axis=-1, keepdims=True)
    y = y-np.mean(y)
    denominator = np.sqrt(np.sum(x*x,axis=-1)*np.sum(y*y))
    return np.divide(np.sum(x*y,axis=-1),denominator,out=np.zeros_like(denominator),where=denominator>1e-12)


def observed_features(frame, env, factors):
    rows=[]
    grouped=frame.groupby('date',sort=True).indices
    for date, indices in grouped.items():
        g=frame.iloc[indices]
        positions=np.asarray(indices)[g.eligible.to_numpy(bool)]
        if len(positions)<3:
            mean_ic=style=breadth=0.
        else:
            r=frame.mark_return.to_numpy()[positions]
            ranks=pd.Series(r).rank().to_numpy()
            scores=np.asarray([env[f][positions] for f in factors])
            mean_ic=float(correlation(scores,ranks).mean())
            style=float(correlation(env['liquidity'][positions][None,:],env['volatility'][positions])[0])
            breadth=float((r>0).mean())
        rows.append(dict(date=date,label_end=g.label_end.max(),benchmark_return=float(g.benchmark_return.iloc[0]),
                         mean_ic=mean_ic,style=style,breadth=breadth))
    return pd.DataFrame(rows)


def multiplier(candidate, env):
    if candidate == 'original':
        return np.ones(len(env['liquidity']))
    feature='liquidity' if candidate.startswith('liquidity') else 'volatility'
    mask=env[feature]>0 if '_high_' in candidate else env[feature]<0
    return 1+.5*mask


def run_market(plan, market, directions, resume):
    dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
    main=ROOT/'runs/unified_six_markets'/market
    fingerprint=input_fingerprint(plan,market,directions)
    frozen=json.loads((main/'protocol.json').read_text())
    if fingerprint != frozen['input_fingerprint']:
        raise ValueError('main data/source fingerprint mismatch')
    source=Path(__file__).read_bytes()+(ROOT/'gp_repair/event_repair.py').read_bytes()
    shadow_path=ROOT/'runs/repair_ablations'/market/'fixed_daily.csv'
    shadow_bytes=shadow_path.read_bytes()
    signature=hashlib.sha256(fingerprint.encode()+source+shadow_bytes).hexdigest()
    done=dest/'protocol.json'
    if resume and done.exists() and json.loads(done.read_text())['signature']==signature:
        print('Already complete',market,flush=True);return
    cfg=configuration(plan,market)
    if asdict(cfg) != frozen['config']:
        # JSON serialisation normalises tuple/list fields.
        if json.loads(json.dumps(asdict(cfg))) != frozen['config']:
            raise ValueError('account configuration mismatch')
    frame=load(plan,market,cfg)
    start=plan['markets'][market]['start']
    frame=frame[frame.date.between(start,plan['end']) & (frame.label_end<=pd.Timestamp(plan['end']))].reset_index(drop=True)
    ev=Evaluator(Panel(frame,{'all':frame},{},{}),cfg);ev.set_factor_directions(directions)
    env=ev.env('all');factors=list(cfg.factors)
    print('features',market,flush=True)
    features=observed_features(frame,env,factors)
    features.to_csv(dest/'observed_features.csv',index=False)
    fixed_protocol=json.loads((shadow_path.parent/'fixed_protocol.json').read_text())
    expected=hashlib.sha256((fingerprint+(ROOT/'scripts/run_repair_ablations.py').read_text()).encode()).hexdigest()
    if fixed_protocol['signature'] != expected:
        raise ValueError('fixed shadow cache fingerprint mismatch')
    raw=pd.read_csv(shadow_path)
    raw.date=pd.to_datetime(raw.date.str[:10])
    shadow=raw.pivot(index='date',columns='policy',values='net_return')
    shadow=shadow.rename(columns={'fixed_'+p:p for p in CANDIDATES})[['original',*CANDIDATES]]
    shadow=shadow.reindex(pd.DatetimeIndex(features.date))
    if shadow.isna().any().any():raise ValueError('missing historical shadow date')
    settled=pd.DatetimeIndex(features.label_end)
    shadow.index=settled
    observed=features.set_index('label_end')[['benchmark_return','mean_ic','style','breadth']]
    operations=pd.read_csv(main/'base_operations.csv').sort_values('quarter')
    initial=str(operations.iloc[0].candidate)
    selected,events=schedules(features.date,shadow,observed,initial=initial)
    selected.to_csv(dest/'schedule.csv',index=False);events.to_csv(dest/'events.csv',index=False)
    daily_choices=selected.pivot(index='date',columns='policy',values='candidate')
    # Identical complete schedules share an execution replay, not stitched returns.
    unique={};aliases={}
    for policy in POLICIES:
        key=tuple(daily_choices[policy])
        if key in unique:aliases[policy]=unique[key]
        else:unique[key]=policy
    representatives=list(unique.values())
    states={p:None for p in ['original',*representatives]}
    audit_states={p:None for p in AUDITS}
    audit_parts=[];parts=[]
    quarters=frame.date.dt.to_period('Q').astype(str).to_numpy()
    for quarter in sorted(set(quarters)):
        view=make_quarter_view(frame,quarter,quarters)
        e={k:v[view.full_mask] for k,v in env.items()}
        base=np.asarray([e[f] for f in factors])
        row_dates=pd.DatetimeIndex(view.full_frame.date)
        for policy in states:
            if policy=='original':signal=base
            else:
                choices=daily_choices[policy].reindex(row_dates).to_numpy()
                mult=np.ones(len(row_dates))
                for candidate in CANDIDATES:
                    mask=choices==candidate
                    if mask.any():mult[mask]=multiplier(candidate,e)[mask]
                signal=base*mult
            account=average_long_only_portfolios(view.full_frame,signal,cfg,initial_states=states[policy],return_terminal_states=True)
            states[policy]=account.attrs['terminal_states']
            d=account[list(ACCOUNT_COLUMNS)].reset_index();d['policy']=policy;parts.append(d)
            if policy in AUDITS:
                audit=average_long_only_portfolios(view.full_frame,signal[[0,-1]],cfg,initial_states=audit_states[policy],return_terminal_states=True)
                audit_states[policy]=audit.attrs['terminal_states']
                a=audit.reset_index();a['policy']=policy;audit_parts.append(a)
        print('event replay',market,quarter,flush=True)
    daily=pd.concat(parts,ignore_index=True)
    for alias, source_policy in aliases.items():
        d=daily[daily.policy==source_policy].copy();d['policy']=alias;daily=pd.concat([daily,d],ignore_index=True)
    reference=pd.read_csv(main/'daily.csv');reference.date=pd.to_datetime(reference.date.str[:10])
    same_returns(daily[daily.policy=='original'],reference[reference.policy=='original'],market+'/original')
    for policy in AUDITS:
        if policy in aliases:
            # If a route is identical, its independent audit follows the same schedule.
            continue
        accounts=[]
        choices=daily_choices[policy].reindex(pd.DatetimeIndex(frame.date)).to_numpy()
        mult=np.ones(len(frame))
        for candidate in CANDIDATES:
            mask=choices==candidate
            if mask.any():mult[mask]=multiplier(candidate,env)[mask]
        for factor in [factors[0],factors[-1]]:
            a=long_only_portfolio(frame,env[factor]*mult,cfg).reset_index();accounts.append(a)
        scalar=accounts[0].copy()
        scalar['net_return']=(accounts[0].net_return+accounts[1].net_return)/2
        audit=pd.concat(audit_parts,ignore_index=True)
        same_returns(audit[audit.policy==policy],scalar,market+'/'+policy+'/independent_two_factor')
    b=reference[reference.policy=='market_state'].copy();b['policy']='quarterly_existing'
    daily=pd.concat([daily,b],ignore_index=True)
    daily['market']=market;daily['quarter']=pd.to_datetime(daily.date).dt.to_period('Q').astype(str)
    daily.to_csv(dest/'daily.csv',index=False)
    perf=pd.DataFrame([dict(market=market,policy=p,**account_performance(g.sort_values('date'))) for p,g in daily.groupby('policy')])
    perf.to_csv(dest/'performance.csv',index=False)
    q=daily.groupby(['market','policy','quarter'],as_index=False).agg(return_=('net_return',compound))
    q['partial_quarter']=q.quarter.isin(['2026Q2']+(['2020Q3'] if market=='star50' else []))
    q.to_csv(dest/'quarterly.csv',index=False)
    periods=[]
    dates=pd.to_datetime(daily.date)
    for name,lo,hi in [('2020_2022','2020-01-01','2022-12-31'),('2023_2026m5','2023-01-01','2026-05-31'),('2021_2026m5','2021-01-01','2026-05-31')]:
        for p,g in daily[dates.between(lo,hi)].groupby('policy'):
            periods.append(dict(market=market,period=name,policy=p,**account_performance(g.sort_values('date'))))
    pd.DataFrame(periods).to_csv(dest/'period_performance.csv',index=False)
    save_json(done,dict(status='complete',signature=signature,input_fingerprint=fingerprint,spec=SPEC,
        initial_candidate=initial,initial_source='frozen causal first-quarter operation; retained during 126-session warmup',
        selection_unit='market; equal-weight 41 factor sleeves, not a separate selector per factor',
        routes=list(POLICIES),aliases=aliases,second_layer=False,
        settlement='strict label_end < execution date',independent_audits=[p for p in AUDITS if p not in aliases],
        inspected_data=True,main_results_untouched=True))
    print('COMPLETE',market,flush=True)


def report():
    markets=[m for m in ['sp500','nasdaq100','csi300','star50','sse50','csi1000'] if (OUT/m/'protocol.json').exists()]
    if not markets:return
    for name in ['performance','quarterly','period_performance']:
        pd.concat([pd.read_csv(OUT/m/(name+'.csv')) for m in markets],ignore_index=True).to_csv(OUT/(name+'.csv'),index=False)
    perf=pd.read_csv(OUT/'performance.csv');q=pd.read_csv(OUT/'quarterly.csv')
    annual=perf.pivot(index='market',columns='policy',values='annual_return')*100
    lines=['# 风险提示触发四种修复：统一比较','',
        '没有第二层、GP或LLM。每次仅从原始A与四种固定50%增强中选择，不继承补丁。六个市场共用预先固定的规则，不按结果定制市场参数。所有提示路线全部报告，不把各市场的事后赢家拼起来。','',
        '选择依据统一为最近126个已经结算交易日的影子账户净收益，胜过原始A才采用。影子账户用于比较历史证据；真实策略切换时继承自己的持仓、现金并扣费，绝不拼接影子账户的未来收益。收益和IC都要求label_end严格早于决策日。','',
        '风险路线每周检查一次，检查触发后至少间隔20个交易日；期间继续使用已选公式，不清仓、不自动退回A。月度/季度控制使用相同126日窗口。原季度B保留此前“两完整季度选择”口径，仅作旧方法对照。最初126个结算日沿用原方法在期初已知的公式，2021年以后的结果另列以减轻预热影响。','',
        '## 全期扣费后年化收益（%）','']
    lines+=table(['路线',*markets],[[NAMES[p],*[f'{annual.loc[m,p]:.3f}' for m in markets]] for p in ['original','quarterly_existing',*POLICIES]])
    lines+=['','## 相对同窗口季度更新的年化增益（百分点）','']
    lines+=table(['路线',*markets,'胜出市场数'],[[NAMES[p],*[f'{annual.loc[m,p]-annual.loc[m,"quarterly_126"]:+.3f}' for m in markets],f'{sum(annual[p]>annual.quarterly_126)}/{len(markets)}'] for p in POLICIES if p!='quarterly_126'])
    periods=pd.read_csv(OUT/'period_performance.csv')
    lines+=['','## 前后分段：相对同窗口季度更新','']
    for period in ['2020_2022','2023_2026m5','2021_2026m5']:
        a=periods[periods.period==period].pivot(index='market',columns='policy',values='annual_return')*100
        lines+=['',period,'']+table(['路线',*markets],[[NAMES[p],*[f'{a.loc[m,p]-a.loc[m,"quarterly_126"]:+.3f}' for m in markets]] for p in POLICIES if p!='quarterly_126'])
    rows=[]
    for m in markets:
        events=pd.read_csv(OUT/m/'events.csv')
        for p in POLICIES:
            x=events[events.policy==p]
            rows.append([m,NAMES[p],len(x),int(x.changed.sum()),*paired_quarter_summary(q,m,p,'quarterly_126')])
    lines+=['','## 更新次数与完整季度表现','','触发次数包括重新检查后仍保留旧公式的情况；实际换式次数单独列。区间为普通配对季度重采样的描述结果，不校正多路线比较与序列依赖。','']
    lines+=table(['市场','路线','触发重选次数','实际换式次数','季度胜数','平均季度差及95%描述区间'],rows)
    lines+=['','## 风险与成本','']+table(['市场','路线','年化收益%','Sharpe','最大回撤%','日均换手%','累计费用%'],[[r.market,NAMES[r.policy],f'{r.annual_return*100:.3f}',f'{r.sharpe:.3f}',f'{r.max_drawdown*100:.3f}',f'{r.mean_daily_turnover*100:.3f}',f'{r.total_cost*100:.3f}'] for r in perf.itertuples()])
    lines+=['','本轮是已查看市场上的开发回放，不是全新确认集。触发信号为整个市场的一组因子账户共用；尚未实现逐因子独立触发。特征、逐次触发、公式日程、费用和协议均保留，A日收益核对主实验，四条预定路线另作首尾两个因子的全期独立标量重放。']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markets',nargs='+');parser.add_argument('--resume',action='store_true')
    parser.add_argument('--report-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.report_only:report();return
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    markets=args.markets or list(plan['markets'])
    if set(markets)-set(plan['markets']):parser.error('unknown market')
    for m in markets:run_market(plan,m,directions,args.resume)
    report()

if __name__=='__main__':main()
