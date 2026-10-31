#!/usr/bin/env python3
"""Compare B, fixed second-stage rules and the frozen GP replay."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
import pandas as pd
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios
from factor_repair.expressions import evaluate
from factor_repair.sources import save_json
from gp_repair.residual_typed_gp import ResidualRepairProgram, ResidualTypedSpace
from gp_repair.typed_repair_gp import GateAtom
from scripts.run_unified_study import configuration, load, input_fingerprint, account_performance, compound, continuous_accounts
from scripts.run_repair_ablations import same_returns
from scripts.report_repair_ablations import paired_quarter_summary, table
from scripts.analysis.evaluate_residual_typed_gp import protected_atom
from scripts.analysis.evaluate_typed_repair_gp import make_quarter_view, ACCOUNT_COLUMNS

# Fixed before replay. HL is the primary rule; the other five are sensitivity
# checks, never alternatives selected from full-period results.
RULES = {
    'static_HL': ('higher', 'lower', .125),
    'static_HH': ('higher', 'higher', .125),
    'static_LH': ('lower', 'higher', .125),
    'static_LL': ('lower', 'lower', .125),
    'static_HL_small': ('higher', 'lower', .0625),
    'static_HL_large': ('higher', 'lower', .25),
}
HIGH_CONFIRMATION_RULES = {
    'static_HH_small': ('higher', 'higher', .0625),
    'static_HH': ('higher', 'higher', .125),
    'static_HH_large': ('higher', 'higher', .25),
}
PRIMARY = 'static_HL'
OUT = ROOT / 'runs/repair_ablations/second_stage'


def formula(factor, candidate, policy, rules=None):
    rules = RULES if rules is None else rules
    incumbent = protected_atom(candidate)
    if incumbent is None:
        return factor
    if policy == 'market_state':
        return ResidualRepairProgram.identity().compile(incumbent, factor)
    liq, vol, strength = rules[policy]
    other = 'volatility' if incumbent.feature == 'liquidity' else 'liquidity'
    atom = GateAtom(other, vol if other == 'volatility' else liq, 0)
    program = ResidualRepairProgram('and', strength, atom, 'fixed_second_stage')
    ResidualTypedSpace().assert_program(program, incumbent)
    return program.compile(incumbent, factor)


def run_market(plan, market, directions, resume, *, rules=None, primary=PRIMARY, output=OUT):
    rules = RULES if rules is None else rules
    dest = output / market; dest.mkdir(parents=True, exist_ok=True)
    main = ROOT / 'runs/unified_six_markets' / market
    protocol = json.loads((main / 'protocol.json').read_text())
    cfg = configuration(plan, market)
    if json.loads(json.dumps(asdict(cfg))) != protocol['config']:
        raise ValueError('account configuration differs from frozen GP')
    fingerprint = input_fingerprint(plan, market, directions)
    if fingerprint != protocol['input_fingerprint']:
        raise ValueError('frozen GP replay is stale')
    signature = hashlib.sha256((fingerprint + Path(__file__).read_text() + json.dumps(rules, sort_keys=True) + primary).encode()).hexdigest()
    done = dest / 'protocol.json'
    if resume and done.exists() and json.loads(done.read_text())['signature'] == signature:
        print('Already complete:', market, flush=True); return
    frame = load(plan, market, cfg)
    start = plan['markets'][market]['start']
    history_start = start if market == 'star50' else '2019-01-01'
    frame = frame[frame.date.between(history_start, plan['end']) & (frame.label_end <= pd.Timestamp(plan['end']))].reset_index(drop=True)
    ev = Evaluator(Panel(frame, {'continuous': frame}, {}, {}), cfg)
    ev.set_factor_directions(directions)
    environment = ev.env('continuous')
    mask = frame.date >= pd.Timestamp(start)
    frame = frame.loc[mask].reset_index(drop=True)
    environment = {k: v[mask] for k, v in environment.items()}
    del ev
    operations = pd.read_csv(main / 'base_operations.csv').set_index('quarter')
    states = {p: None for p in ['original', 'market_state', *rules, 'audit_primary']}
    factors = list(cfg.factors)
    sample = [factors[0], factors[-1]]
    sample_indices = [0, len(factors)-1]
    parts, audit_parts, decisions = [], [], []
    quarters = frame.date.dt.to_period('Q').astype(str).to_numpy()
    for quarter in sorted(set(quarters)):
        candidate = str(operations.loc[quarter, 'candidate'])
        view = make_quarter_view(frame, quarter, quarters)
        env = {k: v[view.full_mask] for k, v in environment.items()}
        for policy in states:
            formulas = [f if policy == 'original' else formula(f, candidate, primary if policy == 'audit_primary' else policy, rules) for f in factors]
            signals = np.asarray([evaluate(expr, env) for expr in formulas])
            if policy == 'audit_primary':
                signals = signals[sample_indices]
                decisions.extend(dict(market=market, quarter=quarter, policy=primary, factor=f, expression=formulas[i]) for f, i in zip(sample, sample_indices))
            account = average_long_only_portfolios(view.full_frame, signals, cfg, initial_states=states[policy], return_terminal_states=True)
            states[policy] = account.attrs['terminal_states']
            daily = account[list(ACCOUNT_COLUMNS)].reset_index().rename(columns={'index': 'date'})
            daily['market'] = market; daily['quarter'] = quarter; daily['policy'] = policy
            (audit_parts if policy == 'audit_primary' else parts).append(daily)
        print(f'fixed second stage {market}/{quarter}', flush=True)
    daily = pd.concat(parts, ignore_index=True)
    reference = pd.read_csv(main / 'daily.csv')
    for policy in ['original', 'market_state']:
        same_returns(daily[daily.policy == policy], reference[reference.policy == policy], market + '/' + policy)
    sample_cfg = replace(cfg, factors={f: cfg.factors[f] for f in sample}, factor_formulas={f: v for f, v in cfg.factor_formulas.items() if f in sample})
    scalar, _ = continuous_accounts(frame, sample_cfg, {f: directions[f] for f in sample}, pd.DataFrame(decisions), market, ['original', primary])
    same_returns(pd.concat(audit_parts, ignore_index=True), scalar[scalar.policy == primary], market + '/two_factor_reference')
    pd.DataFrame(decisions).to_csv(dest / 'audit_decisions.csv', index=False)
    daily = pd.concat([daily, reference[reference.policy == 'residual_typed_gp']], ignore_index=True)
    daily['quarter'] = pd.to_datetime(daily.date).dt.to_period('Q').astype(str)
    daily.to_csv(dest / 'daily.csv', index=False)
    perf = pd.DataFrame([dict(market=market, policy=p, **account_performance(g.sort_values('date'))) for p,g in daily.groupby('policy')])
    perf.to_csv(dest / 'performance.csv', index=False)
    q = daily.groupby(['market','policy','quarter'], as_index=False).agg(return_=('net_return', compound))
    q['partial_quarter'] = q.quarter.isin(['2026Q2'] + (['2020Q3'] if market == 'star50' else []))
    q.to_csv(dest / 'quarterly.csv', index=False)
    periods = []
    for name, lo, hi in [('2020_2022', '2020-01-01', '2022-12-31'), ('2023_2026m5', '2023-01-01', '2026-05-31')]:
        dates = pd.to_datetime(daily.date)
        for policy, group in daily[dates.between(lo,hi)].groupby('policy'):
            periods.append(dict(market=market, period=name, policy=policy, **account_performance(group.sort_values('date'))))
    pd.DataFrame(periods).to_csv(dest / 'period_performance.csv', index=False)
    save_json(done, dict(status='completed', signature=signature, main_input_fingerprint=fingerprint, rules=rules, primary=primary, selection='no result-based static-rule selection', control_replay_verified=['original','market_state'], static_independent_replay_scope=dict(factors=sample, period='full period', tolerance=1e-12), primary_fixed_before_replay=True))
    print(perf[['policy','annual_return']].to_string(index=False), flush=True)


def report():
    complete = [m for m in ['sp500','nasdaq100','csi300','star50','sse50','csi1000'] if (OUT/m/'protocol.json').exists()]
    if not complete: return
    for name in ['performance','quarterly','period_performance']:
        pd.concat([pd.read_csv(OUT/m/(name+'.csv')) for m in complete], ignore_index=True).to_csv(OUT/(name+'.csv'), index=False)
    perf = pd.read_csv(OUT/'performance.csv'); q = pd.read_csv(OUT/'quarterly.csv')
    annual = perf.pivot(index='market', columns='policy', values='annual_return')*100
    lines = ['# 第二轮修复：固定规则、GP与不再修复', '', '三条线共享相同的第一层B；不再修复就是直接使用B，绝不是未经修复的原始因子A。所有结果均为41个因子账户等权、扣费后的连续持仓回放。', '', '固定规则：第一层若用了流动性，第二层就用低波动条件；第一层若用了波动性，第二层就用高流动性条件。只在第一层条件和第二层条件同时满足时，再乘1.125。这一映射和强度事先固定，不按市场、不按季度调参数，也不根据后面结果挑规则。第一层退回A时，第二层也不加补丁。', '', 'GP：沿用已完成主实验，历史评分、复杂度限制和12个候选预算均保持原样。固定规则同样处于GP的合法空间与复杂度边界内。', '', '## 三条线的结果', '', '年化收益单位为%，差值单位为百分点。', '']
    rows=[]
    for m,r in annual.iterrows():
        wins, interval=paired_quarter_summary(q,m,'residual_typed_gp',PRIMARY)
        rows.append([m,f'{r.market_state:.3f}',f'{r[PRIMARY]:.3f}',f'{r.residual_typed_gp:.3f}',f'{r[PRIMARY]-r.market_state:+.3f}',f'{r.residual_typed_gp-r.market_state:+.3f}',f'{r.residual_typed_gp-r[PRIMARY]:+.3f}',wins,interval])
    lines += table(['市场','不加第二层B','固定第二层','GP第二层','固定−B','GP−B','GP−固定','GP季度胜数','平均季度差及95%区间'],rows)
    lines += ['', '## 固定规则的敏感性', '', '把第二个条件的高／低方向四种映射都列出来。主规则仍是HL；其余列不能根据全期收益替换主规则。small和large仅把同一主规则强度改为0.0625、0.25。', '']
    lines += table(['市场',*RULES],[[m,*[f'{r[p]:.3f}' for p in RULES]] for m,r in annual.iterrows()])
    periods=pd.read_csv(OUT/'period_performance.csv')
    lines += ['', '## 前后两段是否一致', '', '只作分段检查，没有用后半段选择规则。数据此前已参与过研究，因此这里报告的是按时间顺序执行的回放，不称为未接触过的确认集。', '']
    lines += table(['市场','阶段','B年化%','固定年化%','GP年化%'],[[m,p,*[f'{r[x]*100:.3f}' for x in ['market_state',PRIMARY,'residual_typed_gp']]] for (m,p),r in periods.pivot(index=['market','period'],columns='policy',values='annual_return').iterrows()])
    lines += ['', '## 收益、风险与费用', '']
    lines += table(['市场','方法','累计收益%','年化收益%','Sharpe','最大回撤%','年化波动%','日均换手%','累计费用%'],[[r.market,r.policy,f'{r.net_total_return*100:.3f}',f'{r.annual_return*100:.3f}',f'{r.sharpe:.3f}',f'{r.max_drawdown*100:.3f}',f'{r.annual_volatility*100:.3f}',f'{r.mean_daily_turnover*100:.3f}',f'{r.total_cost*100:.3f}'] for r in perf[perf.policy.isin(['market_state',PRIMARY,'residual_typed_gp'])].itertuples()])
    lines += ['', 'B和原始因子的全部日收益均与主实验核对；固定主规则另用首尾两个基础因子的全期标量重放核对。GP复用主实验已经通过的全因子独立重放。季度区间为完整季度的配对bootstrap；未完成季度不计入季度胜数与区间。', '', '完成市场：'+', '.join(complete)+'。']



def report_high_confirmation():
    output = OUT/'high_confirmation'
    markets = [m for m in ['sp500','nasdaq100','csi300','star50','sse50','csi1000'] if (output/m/'protocol.json').exists()]
    if not markets:
        return
    for name in ['performance', 'quarterly', 'period_performance']:
        pd.concat([pd.read_csv(output/m/(name+'.csv')) for m in markets], ignore_index=True).to_csv(output/(name+'.csv'), index=False)
    perf = pd.read_csv(output/'performance.csv')
    quarters = pd.read_csv(output/'quarterly.csv')
    periods = pd.read_csv(output/'period_performance.csv')
    annual = perf.pivot(index='market', columns='policy', values='annual_return')*100
    lines = ['# 静态第二层：高状态补充与强度检查', '',
        '第一层不变。若第一层条件是流动性，第二层固定补高波动；若第一层条件是波动，第二层固定补高流动性。只有两个条件同时成立才增强。第一层没有修复时不增加第二层。', '',
        'F = B × (1 + c × C0 × H)，H为另一种特征的高状态，c固定为0.125。全市场、全因子、全季度使用同一映射；没有训练、择优部署或累积补丁。', '',
        '这条方向来自已查看的四种静态方向对比，属于事后提出的探索假设，不是事前注册的新发现。两种相邻强度0.0625和0.25在本轮运行前固定，全部报告，不能按市场挑最好的一列。数据此前已用于研究，前后分段都不冒充新留出集。', '',
        '## 全期扣费后年化收益', '', '单位为%。41个因子独立账户等权，2020年至2026年5月；科创50从发布后开始。', '']
    lines += table(['市场','不加第二层B','增强6.25%','增强12.5%','增强25%','原GP','12.5%−B：百分点'],
        [[m,*[f'{annual.loc[m,p]:.3f}' for p in ['market_state','static_HH_small','static_HH','static_HH_large','residual_typed_gp']],f'{annual.loc[m,"static_HH"]-annual.loc[m,"market_state"]:+.3f}'] for m in markets])
    lines += ['', '## 前后分段：第二层比B多多少', '', '单位为年化收益百分点。三种强度始终固定，不按分段重新选。', '']
    pivot = periods.pivot(index=['market','period'],columns='policy',values='annual_return')*100
    lines += table(['市场','阶段','6.25%−B','12.5%−B','25%−B'],
        [[m,period,*[f'{r[p]-r.market_state:+.3f}' for p in HIGH_CONFIRMATION_RULES]] for (m,period),r in pivot.iterrows()])
    lines += ['', '## 完整季度的胜率和差值区间', '', '季度收益配对差，单位为百分点；排除未完成季度。普通季度重采样区间仅作描述，不校正事后选择与序列依赖，不作为显著性结论。', '']
    lines += table(['市场','12.5%季度胜数','平均季度差及95%描述区间'],[[m,*paired_quarter_summary(quarters,m,'static_HH','market_state')] for m in markets])
    lines += ['', '## 风险和交易成本', '']
    lines += table(['市场','方法','年化收益%','Sharpe','最大回撤%','日均换手%','累计费用%'],
        [[r.market,r.policy,f'{r.annual_return*100:.3f}',f'{r.sharpe:.3f}',f'{r.max_drawdown*100:.3f}',f'{r.mean_daily_turnover*100:.3f}',f'{r.total_cost*100:.3f}'] for r in perf[perf.policy.isin(['market_state','static_HH'])].itertuples()])
    positive = sum(annual.static_HH > annual.market_state)
    robust = sum(all(annual.loc[m,p] > annual.loc[m,'market_state'] for p in HIGH_CONFIRMATION_RULES) for m in markets)
    split_wins = int((pivot.static_HH > pivot.market_state).sum())
    lines += ['', f'主强度全期改善B：{positive}/{len(markets)}个市场；三个强度全都改善B：{robust}/{len(markets)}个市场；主强度前后分段改善：{split_wins}/{len(pivot)}个市场阶段。', '',
        '连续持仓、季度切换成本、因子方向和交易口径与主实验一致。A与B的全部日收益核对主实验；主强度的首尾两个因子作全期独立标量重放核对。新增结果保存在独立探索目录，不替换主图、幻灯片或主实验。']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['original', 'high-confirmation'], default='original')
    p.add_argument('--markets',nargs='+');p.add_argument('--resume',action='store_true');p.add_argument('--report-only',action='store_true')
    args=p.parse_args()
    output = OUT if args.profile == 'original' else OUT/'high_confirmation'
    output.mkdir(parents=True,exist_ok=True)
    reporter = report if args.profile == 'original' else report_high_confirmation
    if args.report_only: reporter();return
    plan=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    directions=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    markets=args.markets or list(plan['markets'])
    if set(markets)-set(plan['markets']):p.error('unknown market')
    for m in markets:
        if args.profile == 'original':
            run_market(plan,m,directions,args.resume)
        else:
            run_market(plan,m,directions,args.resume, rules=HIGH_CONFIRMATION_RULES, primary='static_HH', output=output)
        reporter()

if __name__=='__main__':main()
