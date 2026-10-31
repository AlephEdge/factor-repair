#!/usr/bin/env python3
"""Report completed fixed-condition and equal-budget search ablations."""
from pathlib import Path
import sys
import zlib
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
import pandas as pd


def table(headers, rows):
    return ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|', *['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]]


def paired_quarter_summary(quarters, market, left, right):
    q = quarters[(quarters.market == market) & ~quarters.partial_quarter].pivot(index='quarter', columns='policy', values='return_')
    gain = (q[left] - q[right]).to_numpy(float) * 100
    rng = np.random.default_rng(20261009 + zlib.crc32((market + left + right).encode()))
    draws = rng.choice(gain, size=(10000, len(gain)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return f'{(gain > 1e-10).sum()}/{len(gain)}', f'{gain.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]'


def main():
    output = ROOT / 'runs/repair_ablations'
    perf = pd.read_csv(output / 'performance.csv')
    quarters = pd.read_csv(output / 'quarterly.csv')
    annual = perf.pivot(index='market', columns='policy', values='annual_return') * 100
    complete = list(annual.index)
    lines = ['# 更新频率与搜索方式对照', '', '沿用主实验的六个股票池、41个因子、2020年至2026年5月数据、交易费用和连续持仓。科创50从2020年7月发布后开始；最后一个季度未走完。已有主实验结果直接复用，新增对照不改变主方法。', '', '## 固定条件与季度更新', '', '季度更新仍然按此前两个完整季度选择条件。固定条件分别将四种条件从开始用到结束。全部报告，不挑一个较弱的固定条件来作比较。下表是扣费后年化收益，单位为%。', '']
    cols = ['fixed_liquidity_high_soft', 'fixed_liquidity_low_soft', 'fixed_volatility_high_soft', 'fixed_volatility_low_soft', 'market_state']
    lines += table(['市场', '固定高流动性', '固定低流动性', '固定高波动', '固定低波动', '季度更新B'], [[m, *[f'{annual.loc[m,c]:.3f}' for c in cols]] for m in complete])
    lines += ['', '更直接的消融：将主方法第一次选用的条件固定到期末。两者起点、选择依据和账户完全一致，唯一差别是之后是否每季度更新。科创50开始时没有足够的历史季度，主方法从原始因子开始，所以它的冻结起点也是原始因子。', '']
    prior_rows = []
    prior_wins = 0
    for m in complete:
        operations = pd.read_csv(ROOT / 'runs/unified_six_markets' / m / 'base_operations.csv').sort_values('quarter')
        choice = str(operations.iloc[0].candidate)
        policy = 'fixed_' + choice if choice != 'original' else 'original'
        delta = annual.loc[m,'market_state'] - annual.loc[m,policy]
        prior_wins += delta > 0
        wins, interval = paired_quarter_summary(quarters, m, 'market_state', policy)
        prior_rows.append([m, choice, f'{annual.loc[m,policy]:.3f}', f'{annual.loc[m,"market_state"]:.3f}', f'{delta:+.3f}', wins, interval])
    lines += table(['市场', '与主方法相同的起点', '不更新年化%', '更新年化%', '更新增益：百分点', '更新季度胜数', '平均季度差及95%区间：百分点'], prior_rows)
    lines += ['', '基础条件选择使用此前两个完整季度；两种残差搜索都使用此前三个完整季度评分，均不读取待使用季度的收益。']
    lines += ['', f'季度更新超过冻结起点的市场数：{prior_wins}/{len(prior_rows)}。固定四种中测试期最好者只能作为诊断参照，不能当成可以事前知道的选法。', '', '## GP与直接搜索', '', '直接搜索保留GP的四个起始式子，再从相同合法空间随机抽8个式子；在看到候选分数之前抽完。本实验固定一次随机种子，不按结果换种子。两者最多评估12个候选，使用相同的历史数据、评分、复杂度费用和部署门槛。直接搜索没有交叉、变异与父代选择。', '', '两种方法分别维护自己的真实持仓；历史候选比较也从各自当时的持仓开始。独立全期重放核对实际日收益，避免账户重置产生虚假增益。', '']
    gp_rows = []
    gp_wins = 0
    for m in complete:
        wins, interval = paired_quarter_summary(quarters, m, 'residual_typed_gp', 'random_search')
        delta = annual.loc[m,'residual_typed_gp'] - annual.loc[m,'random_search']
        gp_wins += delta > 1e-9
        gp_rows.append([m, f'{annual.loc[m,"market_state"]:.3f}', f'{annual.loc[m,"random_search"]:.3f}', f'{annual.loc[m,"residual_typed_gp"]:.3f}', f'{delta:+.3f}', wins, interval])
    lines += table(['市场', 'B年化%', '直接搜索年化%', 'GP年化%', 'GP−直接：百分点', 'GP季度胜数', '平均季度差及95%区间：百分点'], gp_rows)
    lines += ['', f'GP年化超过直接搜索的市场数：{gp_wins}/{len(complete)}。季度区间是对完整季度做普通配对bootstrap，仅作探索性描述；这次尚未比较多个随机种子。', '', '## 收益、风险和成本全表', '', '年化收益、波动、回撤、换手和累计费用用百分比表示；Sharpe和信息比率无单位。累计费用为日费用占账户净值比例的求和，不是本金百分比损失。', '']
    lines += table(['市场', '方法', '累计收益%', '年化收益%', 'Sharpe', '信息比率', '年化波动%', '最大回撤%', '日均换手%', '累计费用%'], [[r.market,r.policy,f'{r.net_total_return*100:.3f}',f'{r.annual_return*100:.3f}',f'{r.sharpe:.3f}',f'{r.information_ratio:.3f}',f'{r.annual_volatility*100:.3f}',f'{r.max_drawdown*100:.3f}',f'{r.mean_daily_turnover*100:.3f}',f'{r.total_cost*100:.3f}'] for r in perf.sort_values(['market','policy']).itertuples()])
    lines += ['', '## 实际搜索量', '', '评分次数按每个决策季度去重后求和，包含保留B的候选。历史回放缓存会复用，因此这些次数不等于额外回测次数。GP有时因重复候选未用满预算。', '']
    costs = []
    for m in complete:
        gp = pd.read_csv(ROOT / 'runs/unified_six_markets' / m / 'operations.csv')
        direct = pd.read_csv(output / m / 'operations.csv')
        if list(gp.protected_candidate) != list(direct.protected_candidate):
            raise AssertionError('base choices differ between GP and direct search')
        costs.append(dict(market=m, gp_evaluations=int(gp.attempted_unique_programs.sum()), direct_evaluations=int(direct.attempted_unique_programs.sum()), gp_residual_quarters=int(gp.selected_mode.ne('identity').sum()), direct_residual_quarters=int(direct.selected_mode.ne('identity').sum())))
    pd.DataFrame(costs).to_csv(output / 'search_costs.csv', index=False)
    lines += table(['市场', 'GP评分次数', '直接搜索评分次数', 'GP启用残差季度数', '直接搜索启用残差季度数'], [[r['market'],r['gp_evaluations'],r['direct_evaluations'],r['gp_residual_quarters'],r['direct_residual_quarters']] for r in costs])
    lines += ['', '逐日收益、逐季度收益、选择日志、历史配对收益和持仓快照在本目录逐市场子文件夹中。所有原始日收益的重放核对、直接搜索独立重放和配对缓存抽检必须通过，市场才标记为完成。', '', '完成市场：' + ', '.join(complete) + '。']

if __name__ == '__main__':
    main()
