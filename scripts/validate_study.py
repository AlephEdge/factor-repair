#!/usr/bin/env python3
"""Report returns and the fixed paired permutation test for the current study."""
from __future__ import annotations

import argparse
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
from factor_repair.validation import validate, performance, compare
from scripts.run_unified_study import configuration, load, input_fingerprint

DEFAULT_SOURCE = ROOT/'runs/unified_six_markets'
NAMES = {'sp500': 'S&P500', 'nasdaq100': 'Nasdaq100', 'csi300': '沪深300',
         'star50': '科创50', 'sse50': '上证50', 'csi1000': '中证1000'}
# Completed diagnostic preceding the method-independent validation module.
PREVIOUS_SOURCE = 'defa93b7a7ff7907ea0e4d2b008963824d7affd98dcb006f745986efb97b59c6'
RENAME = {'shuffled_A': 'permuted_A', 'shuffled_B': 'permuted_B'}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def signature(source, market, fingerprint, seed):
    """Record data, method choices, execution, validation and random seed."""
    files = [source/market/name for name in
             ['daily.csv', 'base_operations.csv', 'factor_quarterly.csv']]
    files += [Path(__file__), ROOT/'src/factor_repair/validation.py',
              ROOT/'src/factor_repair/evaluation.py']
    return dict(input_fingerprint=fingerprint, seed=seed,
                files={str(p.relative_to(ROOT)): sha(p) for p in files})


def verify_real_accounts(daily, source, market):
    original = pd.read_csv(source/market/'daily.csv', parse_dates=['date'])
    for label, policy in [('A', 'original'), ('B', 'market_state')]:
        x = daily[daily.policy == label].sort_values('date').set_index('date')
        y = original[original.policy == policy].sort_values('date').set_index('date')
        if not len(x) or not x.index.equals(y.index):
            raise ValueError(f'{market}: validation dates differ from main results')
        for column in ['net_return', 'cost', 'turnover']:
            np.testing.assert_allclose(x[column], y[column], atol=1e-12, rtol=1e-10)


def calculate(plan, source, market, directions, seed):
    """Bind the current B to the general validation function; no rule fitting."""
    cfg = configuration(plan, market)
    frame = load(plan, market, cfg)
    frame = frame[frame.date.between('2019-01-01', plan['end']) &
                  (frame.label_end <= pd.Timestamp(plan['end']))].reset_index(drop=True)
    evaluator = Evaluator(Panel(frame, {'history': frame}, {}, {}), cfg)
    evaluator.set_factor_directions(directions)
    env = evaluator.env('history')
    active = (frame.date >= pd.Timestamp(plan['markets'][market]['start'])).to_numpy()
    frame = frame.loc[active].reset_index(drop=True)
    env = {k: v[active] for k, v in env.items()}
    a = np.stack([env[k] for k in cfg.factors])
    choices = pd.read_csv(source/market/'base_operations.csv').set_index('quarter').candidate
    quarters = frame.date.dt.to_period('Q').astype(str).to_numpy()
    multiplier = np.ones(len(frame))
    for quarter in sorted(set(quarters)):
        choice = str(choices.loc[quarter])
        if choice == 'original':
            continue
        feature, direction, soft = choice.split('_')
        if feature not in ('liquidity', 'volatility') or direction not in ('high', 'low') or soft != 'soft':
            raise ValueError(f'Unknown condition: {choice}')
        condition = env[feature] > 0 if direction == 'high' else env[feature] < 0
        ix = quarters == quarter
        multiplier[ix] += .5*condition[ix]
    l, v = env['liquidity'], env['volatility']
    return validate(frame, a, lambda values: values*multiplier, cfg,
        groups=(l > 0).astype(int)*2+(v > 0), seed=seed, fixed=(l == 0) | (v == 0))[0]


def market_results(plan, source, market, directions, seed):
    fingerprint = input_fingerprint(plan, market, directions)
    main_protocol = json.loads((source/market/'protocol.json').read_text())
    if main_protocol['input_fingerprint'] != fingerprint:
        raise ValueError(f'{market}: main results no longer match the study data and execution')
    current = signature(source, market, fingerprint, seed)
    dest = source/'validation'/market
    record = dest/'protocol.json'
    daily_path = dest/'daily.csv.gz'
    if record.exists() and daily_path.exists():
        saved = json.loads(record.read_text())
        if saved['study'] == current and saved['daily_sha256'] == sha(daily_path):
            daily = pd.read_csv(daily_path, parse_dates=['date'])
            verify_real_accounts(daily, source, market)
            print(f'Validation unchanged: {market}', flush=True)
            return daily, saved
    # Reuse the already executed, boundary-corrected diagnostic after checking
    # its recorded source, data, seed and agreement with the main A/B accounts.
    previous = source/'b_attribution'/market
    previous_record = previous/'protocol.json'
    provenance = None
    if not record.exists() and previous_record.exists():
        old = json.loads(previous_record.read_text())
        if (old.get('source_sha256') == PREVIOUS_SOURCE and old.get('seed') == seed
                and old.get('input_fingerprint') == fingerprint
                and old.get('status') == 'complete'
                and old.get('original_and_B_daily_and_each_factor_quarter_verified')):
            daily = pd.read_csv(previous/'daily.csv.gz', parse_dates=['date'])
            daily['policy'] = daily.policy.replace(RENAME)
            daily = daily[daily.policy.isin(['A', 'B', 'permuted_A', 'permuted_B'])].copy()
            verify_real_accounts(daily, source, market)
            compare(daily)  # Four complete, aligned accounts are required.
            provenance = dict(previous_source_sha256=PREVIOUS_SOURCE,
                              previous_daily_sha256=sha(previous/'daily.csv.gz'))
            print(f'Reusing completed permutation experiment: {market}', flush=True)
    if provenance is None:
        print(f'Calculating validation: {market}', flush=True)
        daily = calculate(plan, source, market, directions, seed)
        verify_real_accounts(daily, source, market)
    dest.mkdir(parents=True, exist_ok=True)
    daily.to_csv(daily_path, index=False)
    saved = dict(study=current, daily_sha256=sha(daily_path),
                 previous_experiment=provenance)
    record.write_text(json.dumps(saved, indent=2)+'\n')
    return daily, saved


def report(source=DEFAULT_SOURCE, output=ROOT/'results', seed=0):
    plan = json.loads((ROOT/'configs/unified_benchmark.json').read_text())
    directions = json.loads((source/'factor_directions.json').read_text())['directions']
    performances, comparisons, records = [], [], {}
    for market in plan['markets']:
        daily, records[market] = market_results(plan, source, market, directions, seed)
        table = performance(daily)
        table.insert(0, 'market', market)
        performances.append(table)
        comparisons.append(dict(market=market, **compare(daily)))
    output.mkdir(parents=True, exist_ok=True)
    perf, comparison = pd.concat(performances, ignore_index=True), pd.DataFrame(comparisons)
    perf.to_csv(output/'validation_performance.csv', index=False)
    comparison.to_csv(output/'validation_comparison.csv', index=False)
    lines = ['# 验证', '',
        'A 是输入的原始因子，B 是方法输出的最终信号。验证独立于修复，不参与选择公式。', '',
        '当前实验每天在高低流动性×高低波动率四组内打乱 A 与股票的对应；不合资格股票和条件恰好为零的边界保持不变。同一份打乱后的 A 分别直接交易和经过固定修复得到 B。历史条件选择不重新拟合，持仓、现金、交易费用连续计算。', '',
        '| 市场 | A累计收益 | B累计收益 | A净年化 | B净年化 | 打乱A净年化 | 打乱B净年化 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for market in plan['markets']:
        t = perf[perf.market == market].set_index('policy')
        values = [t.loc['A', 'cumulative_return'], t.loc['B', 'cumulative_return'],
            *[t.loc[k, 'annual_return'] for k in ['A', 'B', 'permuted_A', 'permuted_B']]]
        lines.append('| '+NAMES[market]+' | '+' | '.join(f'{v:.2%}' for v in values)+' |')
    lines += ['', '配对依赖 =（B−A）−（打乱B−打乱A）。下面使用逐日收益差的算术年化，单位为百分点，不是上表的复合年化差。', '',
        '| 市场 | 真实修复增益 | 打乱后修复增益 | 配对净收益依赖 | 配对毛收益依赖 |',
        '|---|---:|---:|---:|---:|']
    columns = ['real_gain_pp', 'permuted_gain_pp', 'repair_dependence_pp', 'gross_repair_dependence_pp']
    for row in comparisons:
        lines.append('| '+NAMES[row['market']]+' | '+' | '.join(f'{row[k]:+.3f}' for k in columns)+' |')
    lines += ['| 六市场平均 | '+' | '.join(f'{comparison[k].mean():+.3f}' for k in columns)+' |', '',
        '打乱后仍保留增益，会削弱“修复恢复了 A 的股票级选股作用”的解释；它不证明 A 完全无用，因为组间分布关系仍被保留。置换也破坏时间连续性，需结合费用、换手和毛收益阅读。毛收益是在已付费用的真实持仓路径上加回费用，不是零成本重跑。', '',
        f'随机种子为 {seed}，目前是一份置换诊断，不提供显著性结论，也不识别经济因果。完整收益、风险、成本和换手见 validation_performance.csv；配对结果见 validation_comparison.csv。']
    (output/'validation_protocol.json').write_text(json.dumps(dict(
        seed=seed, repetitions=1, selection='held fixed; not refitted after permutation',
        groups='eligible stocks within date and liquidity/volatility halves; zero boundaries unchanged',
        markets=records), indent=2)+'\n')
    return ['validation_performance.csv', 'validation_comparison.csv', 'validation_protocol.json']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=ROOT/'results')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    report(args.source, args.output, args.seed)
