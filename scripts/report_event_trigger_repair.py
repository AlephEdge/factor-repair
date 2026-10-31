#!/usr/bin/env python3
"""Readable event-trigger results, including a frozen-initial frequency control."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import pandas as pd
from scripts.run_event_trigger_repair import OUT,NAMES,report
from scripts.run_unified_study import account_performance
from scripts.report_repair_ablations import table
from gp_repair.event_repair import POLICIES,WARNINGS


def main():
    report()
    markets=['sp500','nasdaq100','csi300','star50','sse50','csi1000']
    missing=[m for m in markets if not (OUT/m/'protocol.json').exists()]
    if missing:raise SystemExit('Incomplete: '+', '.join(missing))
    performance=pd.read_csv(OUT/'performance.csv')
    frozen=[]
    for m in markets:
        ops=pd.read_csv(ROOT/'runs/unified_six_markets'/m/'base_operations.csv').sort_values('quarter')
        candidate=str(ops.iloc[0].candidate)
        daily=pd.read_csv(ROOT/'runs/repair_ablations'/m/'fixed_daily.csv')
        policy='original' if candidate=='original' else 'fixed_'+candidate
        d=daily[daily.policy==policy].copy();d.date=pd.to_datetime(d.date.str[:10])
        frozen.append(dict(market=m,policy='frozen_initial',initial=candidate,**account_performance(d.sort_values('date'))))
    pd.DataFrame(frozen).to_csv(OUT/'frozen_initial_control.csv',index=False)
    performance=pd.concat([performance,pd.DataFrame(frozen)],ignore_index=True)
    annual=performance.pivot(index='market',columns='policy',values='annual_return')*100
    names={**NAMES,'frozen_initial':'固定期初公式'}
    pnames=['original','frozen_initial','quarterly_existing','quarterly_126','monthly_126',*WARNINGS]
    lines=['# 不按日历修复：这一轮的结果','',
        '这轮完全去掉第二层。只比较什么时候重新选择四种第一层修复；四种修复与50%增强幅度都不变，没有GP、LLM和预测模型。每次重选仍从原始因子构造，沿用真实持仓并扣交易费。','',
        '## 测了什么','',
        '市场提示：波动突增、10%市场回撤、趋势转向、上涨宽度下降。结构提示：股票流动性与波动性之间的关系变化。表现提示：原始因子平均IC由正转负、现有修复增益由正转负、其他修复在近期明显占优。另外比较任一类提示触发、至少两类提示确认。','',
        '所有提示每周检查一次，触发后至少间隔20个交易日。触发只是重新比较四种修复，不是清仓；没有触发就继续使用旧公式。只有当时已结算的数据进入判断。全市场使用相同阈值，不根据市场结果挑参数。','',
        '所有新路线都用最近126个已结算交易日选择公式，胜不过原始因子就使用A。季度、月度控制也使用相同窗口，以分开更新频率与选择窗口的影响。“原季度B”是此前的两完整季度方法；“固定期初公式”只用于观察少更新本身能否解释改善，不用于论证修复是否必要。','',
        '## 全期净年化收益（%）','',
        '统一41个因子账户等权，2020年至2026年5月，科创50从发布后开始。固定期初公式使用期初已经知道的选择，没有按后面收益选公式。']
    old_counts={p:int(((annual[p]-annual.quarterly_existing)>1e-9).sum()) for p in WARNINGS}
    matched_counts={p:int(((annual[p]-annual.quarterly_126)>1e-9).sum()) for p in WARNINGS}
    best_old=max(old_counts.values());best_matched=max(matched_counts.values())
    findings=['## 先看结论','',
        f'没有一种事件触发路线在六个市场都超过原季度修复。胜出市场最多的是：'+ '、'.join(names[p] for p,v in old_counts.items() if v==best_old)+f'，各为{best_old}/6。相对同窗口季度对照，最多为{best_matched}/6。','',
        '任一提示就更新没有形成通用改善。信号越多不一定越好，市场风险上升也不等于四种修复应该切换。','',
        '科创50的改善需要拆开看：仅把季度选择改为126个结算交易日，年化已比旧B改善3.46个百分点，不能把所有新增收益都归功于触发机制。','',
        f'Nasdaq100的固定期初公式年化为{annual.loc["nasdaq100","frozen_initial"]:.2f}%，高于本轮全部事件路线。这个市场中，减少错误更新比增加警报更值得关注。','',
        '当前结果支持继续研究条件化更新，但不支持把任何一条提示路线直接替换为统一主方法。不同市场的事后赢家没有被拼接成策略。','']
    insertion=lines.index('## 测了什么')
    lines[insertion:insertion]=findings
    lines+=['']+table(['路线',*markets],[[names[p],*[f'{annual.loc[m,p]:.2f}' for m in markets]] for p in pnames])
    for base,title in [('quarterly_existing','相对原季度修复B'),('quarterly_126','相对同窗口季度更新')]:
        lines+=['',f'## {title}：年化增益（百分点）','']
        lines+=table(['路线',*markets,'胜出市场数'],[[names[p],*[f'{annual.loc[m,p]-annual.loc[m,base]:+.2f}' for m in markets],f'{sum(annual[p]>annual[base])}/6'] for p in ['monthly_126',*WARNINGS]])
    lines+=['','## 实际换了多少次公式','']
    counts={}
    for m in markets:
        e=pd.read_csv(OUT/m/'events.csv')
        counts[m]=e.groupby('policy').changed.sum()
    lines+=table(['路线',*markets],[[names[p],*[int(counts[m].get(p,0)) for m in markets]] for p in POLICIES])
    lines+=['','## 分段与风险','',
        '完整的前后分段、2021年后结果、季度胜率、Sharpe、最大回撤、换手和费用见[完整报告](report.md)。六个市场此前已反复查看，本轮是探索回放，不把多路线中的事后赢家称为已确认方法；也不把不同市场的赢家拼成一条策略。','',
        '这里仍是一个市场的一组41个因子共享触发和修复选择，尚不是逐因子独立触发。触发有效与“少更新就更好”需要分开判断，不能仅靠累计收益认定预警准确。', '',
        'A全期日收益核对主实验；四条预定路线对首尾两个因子进行全期独立标量重放。触发日志记录决策日、证据最晚结算日、触发原因、旧公式、新公式以及实际是否变化。']

if __name__=='__main__':main()
