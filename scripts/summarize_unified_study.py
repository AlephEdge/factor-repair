#!/usr/bin/env python3
"""Summarise every universe, including failed transfers and incomplete quarters."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'runs/unified_six_markets'
NAMES={'sp500':'S&P500','nasdaq100':'Nasdaq100','csi300':'沪深300','star50':'科创50','sse50':'上证50','csi1000':'中证1000'}
LABELS={'original':'原始因子','market_state':'简单修复','residual_typed_gp':'简单修复+GP'}

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',
        *['| '+' | '.join(map(str,row))+' |' for row in rows]])

def main():
    manifest=json.loads((OUTPUT/'manifest.json').read_text())
    if manifest['missing_markets']:raise ValueError('Finish all requested markets before reporting the full study')
    performance=pd.read_csv(OUTPUT/'performance.csv');quarterly=pd.read_csv(OUTPUT/'quarterly.csv')
    factors=pd.read_csv(OUTPUT/'factor_quarterly.csv');rows=[]
    for market in NAMES:
        p=performance[performance.market==market].set_index('policy')
        original=p.loc['original']
        for policy in ['original','market_state','residual_typed_gp']:
            part=p.loc[policy]
            rows.append([NAMES[market],LABELS[policy],f'{part.net_total_return*100:.2f}%',
                f'{part.annual_return*100:.2f}%',f'{(part.annual_return-original.annual_return)*100:+.2f}pp',
                f'{part.sharpe:.2f}',f'{part.information_ratio:.2f}',f'{part.max_drawdown*100:.2f}%'])
    text=['# 六个股票池的统一回放','',
        '2020年1月至2026年5月；科创50从2020年7月23日起。每个市场的41个五日基础因子分别建账户，再每日等权。所有方法使用相同的股票池、持仓比例和费用。',
        '',table(['股票池','方法','累计净收益','年化净收益','年化提升','Sharpe','IR','最大回撤'],rows),'',
        '季度比较只计算完整季度；2026Q2及科创50的2020Q3单独报告，不混入胜率。']
    comparisons=[];bootstrap=[];rng=np.random.default_rng(20261008)
    for market in NAMES:
        q=quarterly[(quarterly.market==market)&~quarterly.partial_quarter]
        for policy in ['market_state','residual_typed_gp']:
            g=q[q.policy==policy].gain.to_numpy()
            sampled=rng.choice(g,size=(10000,len(g)),replace=True).mean(axis=1)
            low,high=np.quantile(sampled,[.025,.975])
            bootstrap.append({'market':market,'policy':policy,'quarters':len(g),'wins':int((g>0).sum()),
                'mean_quarter_gain':float(g.mean()),'ci_low':float(low),'ci_high':float(high),
                'method':'paired quarter bootstrap, exploratory, no multiple-testing correction'})
            comparisons.append([NAMES[market],LABELS[policy],f'{(g>0).sum()}/{len(g)}',f'{g.mean()*100:+.2f}pp',
                f'[{low*100:+.2f}, {high*100:+.2f}]pp'])
    text+=['',table(['股票池','方法','赢原因子的季度','平均季度收益差','95%季度bootstrap区间'],comparisons),'',
        '这些区间按季度抽样，未校正多重比较；不是每个因子都当成独立样本。']
    detail=[];factor_summary=[]
    for market in NAMES:
        f=factors[factors.market==market]
        total=f.groupby(['factor','policy'])['return'].agg(lambda x:np.prod(1+x)-1).unstack('policy')
        total.to_csv(OUTPUT/market/'factor_performance.csv')
        a=total.original;b=total.market_state;gp=total.residual_typed_gp
        detail.append([NAMES[market],len(total),f'{(b>a).sum()}/{len(total)}',f'{(gp>a).sum()}/{len(total)}',
            f'{(gp>b).sum()}/{len(total)}'])
        factor_summary.append({'market':market,'factors':len(total),'simple_above_original':int((b>a).sum()),
            'gp_above_original':int((gp>a).sum()),'gp_above_simple':int((gp>b).sum())})
    text+=['','逐因子比较使用同一段完整账户收益，不把“有一个因子动了”当成整个市场修复成功。','',
        table(['股票池','因子数','简单修复赢原始','GP赢原始','GP赢简单修复'],detail),'',
        '中国的简单修复看最近两个已完成季度。美国按上一季度市场涨跌，选择历史同方向季度中平均增益最高的条件；不足三个匹配时使用全部已完成历史。都允许退回原因子。GP只在保留这层修复的外面搜索小残差，以最近三个已完成季度的配对增益评价。',
        '', '每季度重新构造公式，持仓和现金延续。修复不保证获利，也不保证胜过原因子。所有六个股票池都报告，没有按结果删掉不利市场。',
        '', '数据来源与缺口：美国Yahoo及公开Tiingo/FINSABER及Dolt退市股票补充，中国Qlib社区快照；历史成员另有固定来源。仍缺少部分退市历史、结算及完整中国ST/停牌信息。过往开发也看过中国数据，因此这里是扩展回放，不能当作完全未接触的确认实验。']
    text+=['','逐市场质量信息：']
    quality_rows=[]
    for market in NAMES:
        protocol=json.loads((OUTPUT/market/'protocol.json').read_text());quality=protocol['quality']
        covered=[x['member_feature_coverage'] for x in quality['annual_coverage'] if x['year']>=2020]
        quality_rows.append([NAMES[market],quality['missing_history_count'],f'{min(covered)*100:.2f}%–{max(covered)*100:.2f}%',
            '通过' if protocol['continuous_replay_verified'] else '未通过'])
    text+=['',table(['股票池','整只历史缺失数（含预热期）','年度成员特征覆盖率','连续回放核对'],quality_rows)]
    (OUTPUT/'summary.md').write_text('\n'.join(text)+'\n')
    pd.DataFrame(bootstrap).to_csv(OUTPUT/'quarter_robustness.csv',index=False)
    pd.DataFrame(factor_summary).to_csv(OUTPUT/'factor_summary.csv',index=False)
    print('\n'.join(text[:6]))

if __name__=='__main__':main()
