#!/usr/bin/env python3
"""One predeclared GP sensitivity: retain hard caps, remove AST-return tax."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from dataclasses import asdict,replace
import hashlib,json
import pandas as pd
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.sources import save_json
from gp_repair.residual_typed_gp import ResidualTypedSpace,ResidualTypedGPConfig
from scripts.run_unified_study import configuration,load,input_fingerprint,continuous_accounts,account_performance
from scripts.run_repair_ablations import same_returns
from scripts.analysis.evaluate_residual_typed_gp import run_country_online
from scripts.report_repair_ablations import table
OUT=ROOT/'runs/repair_ablations/second_stage/gp_node_penalty'
MARKETS=['sp500','csi300']


def run(plan,m,directions):
    dest=OUT/m;dest.mkdir(parents=True,exist_ok=True)
    main=ROOT/'runs/unified_six_markets'/m
    proto=json.loads((main/'protocol.json').read_text())
    fingerprint=input_fingerprint(plan,m,directions)
    if fingerprint!=proto['input_fingerprint']:raise ValueError('main replay is stale')
    signature=hashlib.sha256((fingerprint+Path(__file__).read_text()).encode()).hexdigest()
    done=dest/'protocol.json'
    if done.exists() and json.loads(done.read_text())['signature']==signature:return
    cfg=configuration(plan,m)
    if json.loads(json.dumps(asdict(cfg)))!=proto['config']:raise ValueError('account mismatch')
    frame=load(plan,m,cfg)
    frame=frame[frame.date.between('2019-01-01',plan['end']) & (frame.label_end<=pd.Timestamp(plan['end']))].reset_index(drop=True)
    ev=Evaluator(Panel(frame,{'continuous':frame},{},{}),cfg);ev.set_factor_directions(directions)
    env=ev.env('continuous');mask=frame.date>=pd.Timestamp(plan['markets'][m]['start'])
    frame=frame.loc[mask].reset_index(drop=True);env={k:v[mask] for k,v in env.items()};del ev
    prepared={m:dict(frame=frame,environment=env,directions=directions,views={},row_quarters=frame.date.dt.to_period('Q').astype(str).to_numpy())}
    search=replace(ResidualTypedGPConfig(**proto['gp_config']),complexity_penalty_per_extra_node=0)
    country='china' if plan['markets'][m]['country']=='cn' else 'us'
    result=run_country_online(country,dict(markets=[m],config=cfg),prepared,pd.read_csv(main/'base_operations.csv'),dest,ResidualTypedSpace(),search)
    for name,data in result.items():data.to_csv(dest/(name+'.csv'),index=False)
    replay,_=continuous_accounts(frame,cfg,directions,result['decisions'],m,['original','residual_typed_gp'])
    same_returns(result['online_daily'],replay[replay.policy=='residual_typed_gp'],m+'/node_penalty')
    reference=pd.read_csv(main/'daily.csv');reference.date=pd.to_datetime(reference.date)
    changed=result['online_daily'].copy();changed['policy']='gp_no_node_tax';changed.date=pd.to_datetime(changed.date)
    daily=pd.concat([reference,changed],ignore_index=True);daily.to_csv(dest/'daily.csv',index=False)
    rows=[]
    for name,lo,hi in [('full','2020-01-01',plan['end']),('2020_2022','2020-01-01','2022-12-31'),('2023_2026m5','2023-01-01',plan['end'])]:
        for policy,g in daily[daily.date.between(lo,hi)].groupby('policy'):
            rows.append(dict(market=m,period=name,policy=policy,**account_performance(g.sort_values('date'))))
    pd.DataFrame(rows).to_csv(dest/'performance.csv',index=False)
    save_json(done,dict(signature=signature,status='completed',main_input_fingerprint=fingerprint,gp_config=asdict(search),space=asdict(ResidualTypedSpace()),independent_full_replay_verified=True,selection='one globally predefined sensitivity, no future-quarter parameter selection'))


def report():
    complete=[m for m in MARKETS if (OUT/m/'protocol.json').exists()]
    if not complete:return
    perf=pd.concat([pd.read_csv(OUT/m/'performance.csv') for m in complete],ignore_index=True)
    perf.to_csv(OUT/'performance.csv',index=False)
    pivot=perf.pivot(index=['market','period'],columns='policy',values='annual_return')*100
    lines=['# GP节点扣分的单项检查','','只取消把AST新增节点折算为收益扣分；复杂度硬上限、候选空间、12个候选预算、交易费用和原有稳定性门槛均保持一致。没有按季度、市场调整其他参数。这个版本事先统一定义，只在两个市场做探索性检查。','','年化收益单位为%，差值单位为百分点。','']
    lines+=table(['市场','阶段','B','原GP','不扣节点收益的GP','新GP−原GP'],[[m,p,f'{r.market_state:.3f}',f'{r.residual_typed_gp:.3f}',f'{r.gp_no_node_tax:.3f}',f'{r.gp_no_node_tax-r.residual_typed_gp:+.3f}'] for (m,p),r in pivot.iterrows()])
    lines+=['','后半段没有参与参数选择，但数据此前已被查看过，因此仍是因果顺序下的开发回放。新版本的逐日收益已通过全因子独立重放，历史配对缓存通过标量抽检。']


def main():
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    for m in MARKETS:run(plan,m,directions);report()

if __name__=='__main__':main()
