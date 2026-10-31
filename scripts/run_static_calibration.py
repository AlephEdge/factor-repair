#!/usr/bin/env python3
"""Choose one fixed second-stage rule using only pre-2023 settled returns."""
from dataclasses import replace, asdict
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
import pandas as pd
from scripts.run_second_stage_comparison import ROOT, OUT, RULES, formula, configuration, load, Evaluator, Panel, make_quarter_view, evaluate, average_long_only_portfolios, ACCOUNT_COLUMNS, continuous_accounts, same_returns, account_performance, compound, save_json, table
from scripts.run_unified_study import input_fingerprint

CANDIDATES = ['market_state','static_HL','static_HH','static_LH','static_LL']
CUTOFF = pd.Timestamp('2022-12-31')


def choose_once(daily, settled_dates):
    known = daily[pd.to_datetime(daily.date.astype(str).str[:10]).isin(settled_dates) & (pd.to_datetime(daily.date.astype(str).str[:10]) <= CUTOFF) & daily.policy.isin(CANDIDATES)]
    samples = {p: known[known.policy == p].sort_values('date') for p in CANDIDATES}
    dates = pd.to_datetime(samples['market_state'].date).tolist()
    if not dates or any(pd.to_datetime(g.date).tolist() != dates for g in samples.values()):
        raise ValueError('calibration paths do not share settled dates')
    scores = {p: compound(samples[p].net_return) for p in CANDIDATES}
    choice = max(CANDIDATES, key=lambda p: scores[p])
    return choice, scores


def run_market(plan, market, directions):
    dest = OUT / market
    source = dest / 'daily.csv'
    fingerprint = input_fingerprint(plan, market, directions)
    if json.loads((dest/'protocol.json').read_text())['main_input_fingerprint'] != fingerprint:
        raise ValueError('fixed-rule replay is stale')
    cfg = configuration(plan,market)
    main = json.loads((ROOT/'runs/unified_six_markets'/market/'protocol.json').read_text())
    if json.loads(json.dumps(asdict(cfg))) != main['config']:
        raise ValueError('account configuration differs from the frozen experiment')
    signature = hashlib.sha256(source.read_bytes() + Path(__file__).read_bytes() + fingerprint.encode()).hexdigest()
    protocol_path = dest / 'static_calibration_protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())['signature'] == signature:
        print('Already calibrated:',market,flush=True);return
    frame = load(plan,market,cfg)
    start = plan['markets'][market]['start']
    history_start = start if market == 'star50' else '2019-01-01'
    frame = frame[frame.date.between(history_start,plan['end']) & (frame.label_end<=pd.Timestamp(plan['end']))].reset_index(drop=True)
    ev = Evaluator(Panel(frame,{'continuous':frame},{},{}),cfg);ev.set_factor_directions(directions)
    env = ev.env('continuous');mask=frame.date>=pd.Timestamp(start)
    frame=frame.loc[mask].reset_index(drop=True);env={k:v[mask] for k,v in env.items()};del ev
    label_end=frame.groupby('date').label_end.max()
    settled_dates=label_end[label_end<=CUTOFF].index
    daily_source=pd.read_csv(source)
    choice,scores=choose_once(daily_source,settled_dates)
    operations=pd.read_csv(ROOT/'runs/unified_six_markets'/market/'base_operations.csv').set_index('quarter')
    states=None;sample_states=None;parts=[];audit=[];decisions=[]
    factors=list(cfg.factors);sample=[factors[0],factors[-1]];indices=[0,len(factors)-1]
    quarters=frame.date.dt.to_period('Q').astype(str).to_numpy()
    for quarter in sorted(set(quarters)):
        policy='market_state' if quarter<'2023Q1' else choice
        candidate=str(operations.loc[quarter,'candidate'])
        view=make_quarter_view(frame,quarter,quarters);quarter_env={k:v[view.full_mask] for k,v in env.items()}
        expressions=[formula(f,candidate,policy) for f in factors]
        signals=np.asarray([evaluate(e,quarter_env) for e in expressions])
        account=average_long_only_portfolios(view.full_frame,signals,cfg,initial_states=states,return_terminal_states=True)
        states=account.attrs['terminal_states']
        d=account[list(ACCOUNT_COLUMNS)].reset_index().rename(columns={'index':'date'});d['policy']='static_once';d['market']=market;parts.append(d)
        a=average_long_only_portfolios(view.full_frame,signals[indices],cfg,initial_states=sample_states,return_terminal_states=True)
        sample_states=a.attrs['terminal_states'];audit.append(a[list(ACCOUNT_COLUMNS)].reset_index().rename(columns={'index':'date'}))
        decisions.extend(dict(market=market,quarter=quarter,policy='static_once',factor=f,expression=expressions[i]) for f,i in zip(sample,indices))
    daily=pd.concat(parts,ignore_index=True)
    early=pd.to_datetime(daily.date.astype(str).str[:10])<pd.Timestamp('2023-01-01')
    baseline=daily_source[daily_source.policy=='market_state']
    same_returns(daily[early],baseline[pd.to_datetime(baseline.date)<pd.Timestamp('2023-01-01')],market+'/pre-calibration_B')
    sample_cfg=replace(cfg,factors={f:cfg.factors[f] for f in sample},factor_formulas={f:v for f,v in cfg.factor_formulas.items() if f in sample})
    scalar,_=continuous_accounts(frame,sample_cfg,{f:directions[f] for f in sample},pd.DataFrame(decisions),market,['original','static_once'])
    same_returns(pd.concat(audit,ignore_index=True),scalar[scalar.policy=='static_once'],market+'/calibration_reference')
    daily.to_csv(dest/'static_once_daily.csv',index=False)
    late=daily[pd.to_datetime(daily.date.astype(str).str[:10])>=pd.Timestamp('2023-01-01')]
    save_json(protocol_path,dict(signature=signature,choice=choice,calibration_scores=scores,selection_end=str(CUTOFF.date()),max_training_label_end=str(label_end.loc[label_end.index.isin(settled_dates)].max().date()),deployment='2023Q1 onward, unchanged',pre_calibration_B_verified=True,static_reference_factors=sample,late_performance=account_performance(late)))
    print('Static once:',market,choice,'late annual',account_performance(late)['annual_return'],flush=True)


def report():
    rows=[]
    for m in ['sp500','nasdaq100','csi300','star50','sse50','csi1000']:
        p=OUT/m/'static_calibration_protocol.json'
        if not p.exists():continue
        proto=json.loads(p.read_text())
        original=pd.read_csv(OUT/m/'daily.csv')
        original=original[pd.to_datetime(original.date.astype(str).str[:10])>=pd.Timestamp('2023-01-01')]
        b=account_performance(original[original.policy=='market_state'])['annual_return']*100
        gp=account_performance(original[original.policy=='residual_typed_gp'])['annual_return']*100
        fixed=proto['late_performance']['annual_return']*100
        rows.append([m,proto['choice'],f'{b:.3f}',f'{fixed:.3f}',f'{gp:.3f}',f'{fixed-b:+.3f}',f'{gp-fixed:+.3f}'])
    lines=['# 只用前段选一次的静态第二轮', '', '只用2020—2022年已结算的收益，选择四种固定方向之一，强度统一为0.125；若不如B，就不加第二轮。2023年起锁定，不再重选。各市场选择的方向允许不同，但不能看2023年后的表现来选。', '', '实际账户在2023年前沿用B；换公式时承接自己的B持仓并计入换仓费用，没有借用固定规则影子账户的持仓。下面仅比较2023年至2026年5月的表现，年化收益单位为%，差值单位为百分点。', '']
    lines+=table(['市场','前段选定的固定规则','不加第二层B','固定第二层','GP第二层','固定−B','GP−固定'],rows)
    lines+=['', '训练末端按label_end过滤，2023年后数据不参与规则选择。此前已查看过这批数据，这项结果属于按时间顺序执行的开发回放。所有选择分数、部署日期、费用与独立重放核对记录均保存在逐市场文件夹。']


def main():
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    for m in plan['markets']:run_market(plan,m,directions);report()

if __name__=='__main__':main()
