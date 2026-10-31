#!/usr/bin/env python3
"""Report all incumbent-validity rules without market-wise winner selection."""
from pathlib import Path
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import pandas as pd
from gp_repair.repair_validity import POLICIES,NAMES
from scripts.run_repair_validity import OUT
from scripts.run_unified_study import account_performance
from scripts.report_repair_ablations import table,paired_quarter_summary

MARKETS=['sp500','nasdaq100','csi300','star50','sse50','csi1000']


def main():
    missing=[m for m in MARKETS if not (OUT/m/'protocol.json').exists() or not json.loads((OUT/m/'protocol.json').read_text()).get('validity_signature')]
    if missing:raise SystemExit('Incomplete: '+', '.join(missing))
    for name in ['performance','quarterly','period_performance']:
        pd.concat([pd.read_csv(OUT/m/(name+'.csv')) for m in MARKETS],ignore_index=True).to_csv(OUT/(name+'.csv'),index=False)
    perf=pd.read_csv(OUT/'performance.csv');q=pd.read_csv(OUT/'quarterly.csv')
    extra=[]
    for m in MARKETS:
        old=pd.read_csv(ROOT/'runs/event_trigger_repair'/m/'performance.csv')
        extra.append(old[old.policy.isin(['quarterly_126','monthly_126'])])
    frozen=pd.read_csv(ROOT/'runs/event_trigger_repair/frozen_initial_control.csv')
    perf=pd.concat([perf,*extra,frozen],ignore_index=True)
    annual=perf.pivot(index='market',columns='policy',values='annual_return')*100
    names={**NAMES,'original':'原始A','quarterly_existing':'原季度修复B','quarterly_126':'季度更新·126日',
           'monthly_126':'月度更新·126日','frozen_initial':'固定期初公式'}
    routes=['original','frozen_initial','quarterly_existing','quarterly_126','quarterly_63',*[p for p in POLICIES if p!='quarterly_63']]
    lines=['# 识别旧修复是否仍适用','',
        '这一轮不看一般市场风险，直接比较旧修复、原始因子A和其他四种修复。旧修复没有失去优势时尽量不动；出现持续证据后才换。无GP、LLM、回归、第二层或市场专属参数。全部路线完整报告，没有根据测试期逐市场挑赢家。','',
        '## 比较哪些规则','']
    lines+=table(['规则','何时变化'],[
        [names['quarterly_63'],'每个季度按过去63个结算日选最好的原始A或修复，作为同窗口对照。'],
        [names['relative_20_63'],'63日领先者在最近20日和63日都超过旧修复，才切换。'],
        [names['relative_20_63_se'],'在上一条基础上，63日配对日增益均值还要超过1个标准误。'],
        [names['break_then_replace'],'旧修复在20日、63日都不如A，才撤销；新修复两个窗口都超过A才接替，否则退回A。'],
        [names['agreement_20_63_126'],'20日、63日、126日都选同一个候选，且63日相对旧修复通过误差门槛，才切换。'],
        [names['revert_restore'],'只在期初修复与A之间切换；原补丁20日、63日都落后则撤回，都领先则恢复，不另选条件。'],
        [names['relative_63_126'],'126日领先者在63日和126日都超过旧修复，126日配对日增益均值还要超过1个标准误。']])
    lines+=['','“一个标准误”只是固定的保守筛选门槛，不等于完成显著性检验。事件规则每周检查，真正换式后至少间隔20个交易日；未通过就继续旧公式。最初126个结算日沿用期初已经知道的选择。各策略真实持仓连续运行，扣买卖费用，不拼接影子账户收益。','',
        '## 全期扣费后年化收益（%）','',
        '统一41个因子账户等权，2020年至2026年5月；科创50从发布后开始。仍是一个市场共用切换规则和修复选择，不是逐因子独立触发。','']
    counts=[]
    for p in POLICIES:
        if p=='quarterly_63':continue
        counts.append([names[p],f'{int(((annual[p]-annual.quarterly_existing)>1e-9).sum())}/6',
                       f'{int(((annual[p]-annual.quarterly_126)>1e-9).sum())}/6',
                       f'{int(((annual[p]-annual.quarterly_63)>1e-9).sum())}/6'])
    findings=['## 这一轮找到什么','',
        '还没有找到可以统一替代已有季度修复的规则。长期优势确认超过原季度B的四个市场，但只超过126日季度对照的两个市场。其他规则的改善更局部。','',
        '长期优势确认在六个市场都超过63日季度选择，但63日季度选择本身比原来的126日季度对照更差，不能拿这个六胜当成预警机制成功。','',
        '直接按最近20日、63日的领先切换最容易误换；加误差门槛或长窗口确认能够减少这类损失，但尚未可靠地区分临时起伏与持续失效。仅撤回A、等待原补丁恢复，也没有稳定改善。','',
        '以下全是已经查看过数据后的探索回放；规则简单可以减少自由度，但没有消除选择偏差。没有为赢而替换对照、拼接市场赢家或修改主结果。','']
    findings+=table(['规则','胜过原季度B','胜过126日季度对照','胜过63日季度对照'],counts)+['']
    insertion=lines.index('## 比较哪些规则')
    lines[insertion:insertion]=findings
    lines+=table(['路线',*MARKETS],[[names[p],*[f'{annual.loc[m,p]:.3f}' for m in MARKETS]] for p in routes])
    for base,title in [('quarterly_existing','相对原季度修复B'),('quarterly_63','相对同窗口63日季度选择')]:
        lines+=['',f'## {title}：年化增益（百分点）','']
        lines+=table(['路线',*MARKETS,'胜出市场数'],[[names[p],*[f'{annual.loc[m,p]-annual.loc[m,base]:+.3f}' for m in MARKETS],f'{int(((annual[p]-annual[base])>1e-9).sum())}/6'] for p in POLICIES if p!=base])
    periods=pd.read_csv(OUT/'period_performance.csv')
    lines+=['','## 前后分段：相对同窗口季度选择','']
    for period in ['2020_2022','2023_2026m5','2021_2026m5']:
        a=periods[periods.period==period].pivot(index='market',columns='policy',values='annual_return')*100
        lines+=['',period,'']+table(['路线',*MARKETS],[[names[p],*[f'{a.loc[m,p]-a.loc[m,"quarterly_63"]:+.3f}' for m in MARKETS]] for p in POLICIES if p!='quarterly_63'])
    lines+=['','## 实际换式次数与完整季度差','',
        '检查次数包含拒绝换式；实际换式次数只计公式发生变化。季度区间为普通配对重采样描述，不校正重叠、序列依赖与多规则选择。','']
    rows=[]
    for m in MARKETS:
        e=pd.read_csv(OUT/m/'events.csv')
        for p in POLICIES:
            g=e[e.policy==p]
            rows.append([m,names[p],len(g),int(g.changed.sum()),*paired_quarter_summary(q,m,p,'quarterly_63')])
    lines+=table(['市场','路线','检查次数','实际换式次数','季度胜数','平均季度差及95%描述区间'],rows)
    lines+=['','## 风险与费用','']+table(['市场','路线','年化收益%','Sharpe','最大回撤%','日均换手%','累计费用%'],[[r.market,names[r.policy],f'{r.annual_return*100:.3f}',f'{r.sharpe:.3f}',f'{r.max_drawdown*100:.3f}',f'{r.mean_daily_turnover*100:.3f}',f'{r.total_cost*100:.3f}'] for r in perf[perf.policy.isin(routes)].itertuples()])
    lines+=['','## 诊断与边界','',
        '此前诊断只抽取旧季度路线中“126日选择想换成另一个公式”的周度时点。未来63日的固定影子收益差用于观察换式是否可能有利；这些窗口重叠、持仓起点不同，不是可交易净值、独立样本或新验证集。诊断数据完整保留在diagnostic_shadow_labels.csv。','',
        '当前规则是根据已经查看的数据提出的探索方案，规则短也不能消除研究选择偏差。没有逐市场选规则、没有未来收益进入实际选择、没有将事后最好的各段拼起来。A全期日收益核对主实验，四条预定路线对首尾两个因子另作全期标量重放；别名路线复用相同完整日程，协议注明实际独立审计范围。主图和幻灯片未改。']
    print(annual.reindex(MARKETS)[routes].T.round(3).to_string())

if __name__=='__main__':main()
