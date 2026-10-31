#!/usr/bin/env python3
"""Publish measured five-method results and render the one main PDF."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'sp500': 'S&P500', 'nasdaq100': 'Nasdaq100', 'csi300': '沪深300',
         'star50': '科创50', 'sse50': '上证50', 'csi1000': '中证1000'}
METHOD_NAMES = {'condition': '条件修复基线', 'error_correction': '判断纠错',
    'measurement_recovery': '测量恢复', 'learned_repair': '学习修复算法',
    'decision_focused': '决策导向修复'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _export(source, output):
    source, output = source.resolve(), output.resolve()
    protocol = json.loads((source/'protocol.json').read_text())
    methods = protocol['plan']['methods']
    method_names = {name: METHOD_NAMES.get(name, name) for name in methods}
    method_names.update(protocol['plan'].get('method_names', {}))
    if not protocol['complete'] or set(protocol['markets']) != set(NAMES):
        raise ValueError('All six markets must complete before publishing the comparison')
    for market in protocol['markets']:
        record = json.loads((source/'markets'/market/'protocol.json').read_text())
        if record['factors'] != protocol['factors']:
            raise ValueError(f'{market}: factor set differs from the common comparison')
        for filename, expected in record['files'].items():
            if digest(source/'markets'/market/filename) != expected:
                raise ValueError(f'{market}: modified result file {filename}')
    output.mkdir(parents=True, exist_ok=True)
    files = []
    tables = {}
    for name in ['daily', 'performance', 'prediction']:
        table = pd.concat([pd.read_csv(source/'markets'/market/f'{name}.csv')
                           for market in protocol['markets']], ignore_index=True)
        pd.testing.assert_frame_equal(table, pd.read_csv(source/f'{name}.csv'), check_dtype=False,
                                      rtol=1e-10, atol=1e-12)
        tables[name] = table
        filename = f'method_{name}.csv'
        table.to_csv(output/filename, index=False)
        files.append(filename)
    rows = []
    for market in protocol['markets']:
        daily = tables['daily'].loc[tables['daily'].market.eq(market)].pivot(
            index='date', columns='method', values='net_return')
        for method in methods:
            gain = daily[method]-daily.original
            permuted_gain = daily['permuted_'+method]-daily.permuted_original
            rows.append(dict(market=market, method=method,
                real_gain_pp=gain.mean()*252*100,
                permuted_gain_pp=permuted_gain.mean()*252*100,
                repair_dependence_pp=(gain-permuted_gain).mean()*252*100))
    tables['comparison'] = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(tables['comparison'], pd.read_csv(source/'comparison.csv'),
                                  check_dtype=False, rtol=1e-10, atol=1e-12)
    tables['comparison'].to_csv(output/'method_comparison.csv', index=False)
    files.append('method_comparison.csv')
    models = {name: json.loads((source/'models'/name/'protocol.json').read_text())
              for name in methods if (source/'models'/name/'protocol.json').exists()}
    for name, record in models.items():
        record['fit_details'] = {path.name: json.loads(path.read_text())
            for path in sorted((source/'models'/name).glob('*.json'))
            if path.name != 'protocol.json' and path.stat().st_size < 1_000_000}
    runtime = json.loads((source/'environment.json').read_text()) if (source/'environment.json').exists() else None
    public = dict(protocol, fitted_models=models, runtime=runtime,
        measurement='natural test observations in the common return comparison; controlled noise recovery separately reported',
        bar_metric='252 * 100 * mean[(method - original) - (permuted_method - permuted_original)]',
        permutation='one joint A-vector permutation within date and 2x2 liquidity/volatility groups; exact-zero boundaries fixed; fitted parameters fixed; meta uses unchanged actual-label history; causal within-batch observation memory follows the supplied real or shuffled A',
        aggregation='41 independent factor accounts; equal weight in daily returns, then compound; no simulated transfers between factor accounts')
    if protocol['plan'].get('independent_refinement'):
        public['plan'] = dict(protocol['plan'])
        public['plan']['limitations'] = [value.replace(
            'Measurement recovery is trained on controlled observation noise; successful reconstruction alone is not evidence of economic improvement.',
            'Measurement reconstruction targets observed factors, not an identified latent truth; reconstruction success alone is not evidence of economic improvement.')
            for value in protocol['plan'].get('limitations', [])]
    (output/'method_protocol.json').write_text(json.dumps(public, indent=2)+'\n')
    files.append('method_protocol.json')
    summaries = [pd.read_csv(path).assign(market=market)
                 for market in protocol['markets']
                 if (path := source/'markets'/market/'measurement_recovery_mse.csv').exists()]
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(output/'method_recovery.csv', index=False)
        files.append('method_recovery.csv')
    else:
        (output/'method_recovery.csv').unlink(missing_ok=True)
    perf = tables['performance'].set_index(['market', 'method'])
    comparison = tables['comparison'].set_index(['market', 'method'])
    lines = ['# 五方法共同评测', '',
        '全部方法使用41个基础因子。新方法在Nasdaq100的2019—2022年训练，2023年验证；共同评测2024年1月至2026年5月已结算数据。条件修复基线使用当时已经确定的季度选择。原因子方向沿用2018年冻结记录。', '',
        '每个因子独立建账户，持股数为股票池标称规模的20%，每日最多替换目标持股数的10%；买入5bps、卖出15bps。各因子账户每日收益等权汇总后复利，期初现金一致，期内不按季度重置。', '',
        '| 市场 | 原A累计净收益 | '+' | '.join(method_names[m] for m in methods)+' |',
        '|---|'+'---:|'*(len(methods)+1)]
    for market in NAMES:
        values = [perf.loc[(market, method), 'net_total_return'] for method in ['original', *methods]]
        lines.append('| '+NAMES[market]+' | '+' | '.join(f'{v:+.2%}' for v in values)+' |')
    lines += ['', '## 相对原A的复合年化收益变化', '',
        '| 市场 | '+' | '.join(method_names[m] for m in methods)+' |',
        '|---|'+'---:|'*len(methods)]
    means = []
    for market in NAMES:
        values = [100*(perf.loc[(market, method), 'annual_return']-
                       perf.loc[(market, 'original'), 'annual_return']) for method in methods]
        means.append(values)
        lines.append('| '+NAMES[market]+' | '+' | '.join(f'{v:+.2f}pp' for v in values)+' |')
    lines.append('| 六市场均值 | '+' | '.join(f'{v:+.2f}pp' for v in np.mean(means, axis=0))+' |')
    lines += ['', '## 置换后的配对检验', '',
        '指标为真实修复增益减去置换后修复增益，按逐日净收益差算术年化，单位为百分点／年，不同于上表的复合年化差。所有方法使用同一份A向量联合置换，保留因子之间的对应关系；流动性与波动率分组固定，模型不重训，元学习月适应仍使用相同的已结算真实历史。', '',
        '| 市场 | '+' | '.join(method_names[m] for m in methods)+' |',
        '|---|'+'---:|'*len(methods)]
    for market in NAMES:
        values = [comparison.loc[(market, method), 'repair_dependence_pp'] for method in methods]
        lines.append('| '+NAMES[market]+' | '+' | '.join(f'{v:+.3f}' for v in values)+' |')
    lines += ['', '## 实验范围', '',
        '判断纠错使用逐因子浅树和8个排名锚点；测量恢复用34通道MLP恢复观测，7个预先排除的通道保持原值；元学习在28个因子上训练、另外13个因子按两组族留出，但共同收益表使用全部41个；决策导向修复使用预先固定的16个Sobol候选及零调整，由训练和验证期选择。', '',
        '测量恢复在这张收益表中接收完整、未经人为损坏的真实观测。受控噪声恢复MSE另见method_recovery.csv，不把恢复误差下降当作收益提高。', '',
        '净收益、Sharpe、IR、波动率、回撤、换手、费用及现金见method_performance.csv；逐因子预测表现见method_prediction.csv；逐日账户见method_daily.csv。', '',
        '只有一个训练种子和一份固定置换，属于首轮方法比较，不作确认性显著性或因果结论。这些市场与年份已经参与开发；美国股票池有重叠。所有正负结果一并保留。']
    if protocol['plan'].get('independent_refinement'):
        lines[2] = ('全部方法使用41个基础因子。本轮五方法分别由不继承对话历史的子Agent独立修改，'
            '未提供旧成绩或指定输入特征。统一使用Nasdaq100的2019—2022年训练、2023年验证；'
            '修改冻结后共同评测2024年1月至2026年5月已结算数据。原因子方向沿用2018年冻结记录。')
        lines[2] = protocol['plan'].get('description', lines[2])
        start = lines.index('## 实验范围') + 2
        lines[start:start+3] = [
            '本轮方法实现与训练选择记录见method_protocol.json的plan.method_modules与fitted_models。'
            '旧版本源代码和结果保留在原实验目录；本轮不根据共同评测结果回选修改。', '',
            '测量恢复的收益表使用完整、未经人为损坏的真实观测；重建指标不替代收益评测。']
        reference = ROOT/protocol['plan']['reference']
        old_performance = pd.read_csv(reference/'performance.csv').set_index(['market', 'method'])
        old_comparison = pd.read_csv(reference/'comparison.csv').set_index(['market', 'method'])
        records = []
        for market in NAMES:
            baseline = perf.loc[(market, 'original'), 'annual_return']
            if not np.isclose(baseline, old_performance.loc[(market, 'original'), 'annual_return']):
                raise ValueError(f'{market}: original reference changed between experiments')
            for method in methods:
                records.append(dict(market=market, method=method,
                    old_gain_pp=100*((old_performance.loc[(market, method), 'annual_return'] if (market, method) in old_performance.index else np.nan)-baseline),
                    new_gain_pp=100*(perf.loc[(market, method), 'annual_return']-baseline),
                    old_bar_pp=old_comparison.loc[(market, method), 'repair_dependence_pp'] if (market, method) in old_comparison.index else np.nan,
                    new_bar_pp=comparison.loc[(market, method), 'repair_dependence_pp']))
        revisions = pd.DataFrame(records)
        revisions.to_csv(output/'method_refinement.csv', index=False)
        files.append('method_refinement.csv')
        lines += ['', '## 独立修改前后', '',
            '下表为同一六市场的等权均值。修改选择只使用训练与验证数据；共同评测后不回选版本。'
            '各市场完整新旧结果见method_refinement.csv。', '',
            '| 方法 | 原版年化提升 | 修改后年化提升 | 原版柱指标 | 修改后柱指标 |',
            '|---|---:|---:|---:|---:|']
        for method in methods:
            row = revisions.loc[revisions.method.eq(method)].mean(numeric_only=True)
            lines.append('| '+method_names[method]+' | '+' | '.join(
                (f'{row[key]:+.3f}' if pd.notna(row[key]) else '—') for key in ['old_gain_pp', 'new_gain_pp', 'old_bar_pp', 'new_bar_pp'])+' |')
        if protocol['plan'].get('selection_context'):
            lines = [line.replace('本轮不根据共同评测结果回选修改。',
                '各子方案在共同评测前冻结；当前五方法列表包含开发期方法选择。').replace(
                '修改选择只使用训练与验证数据；共同评测后不回选版本。',
                '子方案参数在训练及验证期确定；本表记录开发期的最终方法列表，不是未经使用的新数据确认。')
                for line in lines]
    subprocess.run([sys.executable, str(ROOT/'plots/current_validation/plot_unified.py'),
        '--input', str(output/'method_daily.csv'), '--output', str(output/'main_result.pdf')],
        check=True, cwd=ROOT)
    files.append('main_result.pdf')
    # Keep the historical result tables, but maintain exactly one main figure.
    manifest_path = output/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'files': []}
    source_name = source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source)
    previous_source = manifest.get('source')
    historical = list(manifest.get('historical_sources', []))
    for item in (manifest.get('historical_source'), previous_source):
        if item and item != source_name and item not in historical:
            historical.append(item)
    manifest['historical_sources'] = historical
    manifest['source'] = source_name
    if 'policies' in manifest:
        manifest['historical_policies'] = manifest.pop('policies')
    manifest['methods'] = ['original', *methods]
    existing = {r['path'] for r in manifest['files'] if (output/r['path']).exists()}
    names = sorted(existing | set(files))
    manifest['main_comparison'] = 'method_protocol.json'
    previous_files = {record['path']: record for record in manifest['files']}
    manifest['files'] = [dict(path=name, bytes=(output/name).stat().st_size,
        sha256=digest(output/name), source=source_name if name in files else
        previous_files.get(name, {}).get('source',
            previous_source if name.startswith('method_') else manifest.get('historical_source', previous_source)))
        for name in names]
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')

def export(source, output):
    # Validate and render a complete staged result before touching public files.
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.result-export-', dir=output.parent) as directory:
        staged = Path(directory)/'results'
        if output.exists():
            shutil.copytree(output, staged)
        else:
            staged.mkdir()
        _export(Path(source), staged)
        output.mkdir(parents=True, exist_ok=True)
        missing_recovery = not (staged/'method_recovery.csv').exists()
        for path in sorted(staged.iterdir(), key=lambda path: path.name == 'manifest.json'):
            if path.is_file():
                os.replace(path, output/path.name)
        if missing_recovery:
            (output/'method_recovery.csv').unlink(missing_ok=True)
    print(f'Published five-method comparison: {output}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path)
    p.add_argument('--output', type=Path, default=ROOT/'results')
    args = p.parse_args()
    source = args.source
    if source is None:
        manifest = ROOT/'results/manifest.json'
        source = ROOT/(json.loads(manifest.read_text()).get('source', 'runs/method_comparison')
                       if manifest.exists() else 'runs/method_comparison')
    export(source, args.output)
