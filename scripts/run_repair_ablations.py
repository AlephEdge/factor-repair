#!/usr/bin/env python3
"""Two controlled ablations; reuse the frozen main replay without changing it."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
import pandas as pd
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios
from factor_repair.expressions import evaluate
from factor_repair.sources import save_json
from gp_repair.residual_typed_gp import ProtectedResidualTypedGP, ResidualRepairProgram, ResidualTypedSpace, ResidualTypedGPConfig
from gp_repair.typed_repair_gp import GateAtom
from scripts.run_unified_study import configuration, load, input_fingerprint, CANDIDATES, canonical_expression, account_performance, compound, continuous_accounts
from scripts.analysis import evaluate_residual_typed_gp as online
from scripts.analysis.evaluate_typed_repair_gp import make_quarter_view, ACCOUNT_COLUMNS


class BudgetMatchedRandomSearch(ProtectedResidualTypedGP):
    """Same space, seeds, fitness and deployment gates; no genetic evolution.

    Keep the four GP seeds, draw the remaining budget without replacement
    before seeing any fitness, and let the production rank/gate code select.
    """
    def search(self, incumbent, evaluator):
        seeds = list(self.space.fixed_seeds())
        pool = []
        for feature in self.space.features:
            for direction in ('higher', 'lower'):
                for threshold in self.space.thresholds:
                    atom = GateAtom(feature, direction, threshold)
                    for strength in self.space.intensities:
                        program = ResidualRepairProgram('and', strength, atom, 'random_search', ('uniform_draw',))
                        if self.space.program_valid(program, incumbent):
                            pool.append(program)
        rng = random.Random(self.config.seed)
        count = self.config.max_unique_evaluations - len(seeds)
        self.drawn = seeds + rng.sample(pool, count)
        assert len({p.canonical_key for p in self.drawn}) == self.config.max_unique_evaluations
        return super().search(incumbent, evaluator)

    def _initial_population(self):
        return self.drawn


def fixed_replays(frame, cfg, environment, market, output):
    states = {p: None for p in ['original', *CANDIDATES]}
    parts = []
    quarters = frame.date.dt.to_period('Q').astype(str).to_numpy()
    for quarter in sorted(set(quarters)):
        view = make_quarter_view(frame, quarter, quarters)
        env = {k: v[view.full_mask] for k, v in environment.items()}
        for policy in states:
            signals = np.asarray([evaluate(f if policy == 'original' else canonical_expression(f, policy, ''), env) for f in cfg.factors])
            account = average_long_only_portfolios(view.full_frame, signals, cfg, initial_states=states[policy], return_terminal_states=True)
            states[policy] = account.attrs['terminal_states']
            daily = account[list(ACCOUNT_COLUMNS)].reset_index().rename(columns={'index': 'date'})
            daily['market'] = market
            daily['policy'] = policy if policy == 'original' else 'fixed_' + policy
            daily['quarter'] = quarter
            parts.append(daily)
        print(f'fixed conditions {market}/{quarter}', flush=True)
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(output / 'fixed_daily.csv', index=False)
    return result


def same_returns(actual, reference, label):
    left = actual.copy(); right = reference.copy()
    left['date'] = pd.to_datetime(left.date); right['date'] = pd.to_datetime(right.date)
    left = left.set_index('date').sort_index(); right = right.set_index('date').sort_index()
    if not left.index.equals(right.index) or not np.allclose(left.net_return, right.net_return, rtol=1e-10, atol=1e-12):
        raise AssertionError(label + ': continuous replay mismatch')


def run_market(plan, market, directions, dest, resume):
    dest.mkdir(parents=True, exist_ok=True)
    main = ROOT / 'runs/unified_six_markets' / market
    fingerprint = input_fingerprint(plan, market, directions)
    main_protocol = json.loads((main / 'protocol.json').read_text())
    if main_protocol['input_fingerprint'] != fingerprint:
        raise ValueError(f'{market}: frozen main replay is stale')
    signature = hashlib.sha256((fingerprint + Path(__file__).read_text()).encode()).hexdigest()
    done = dest / 'protocol.json'
    if resume and done.exists() and json.loads(done.read_text())['signature'] == signature:
        print('Already complete:', market, flush=True)
        return
    cfg = configuration(plan, market)
    frame = load(plan, market, cfg)
    start = max('2019-01-01', plan['markets'][market]['start']) if market == 'star50' else '2019-01-01'
    history = frame[frame.date.between(start, plan['end']) & (frame.label_end <= pd.Timestamp(plan['end']))].reset_index(drop=True)
    ev = Evaluator(Panel(history, {'continuous': history}, {}, {}), cfg)
    ev.set_factor_directions(directions)
    env = ev.env('continuous')
    mask = history.date >= pd.Timestamp(plan['markets'][market]['start'])
    frame = history.loc[mask].reset_index(drop=True)
    env = {k: v[mask] for k, v in env.items()}
    del history, ev
    baseline = pd.read_csv(main / 'daily.csv')
    fixed_path = dest / 'fixed_protocol.json'
    if resume and fixed_path.exists() and json.loads(fixed_path.read_text())['signature'] == signature:
        fixed = pd.read_csv(dest / 'fixed_daily.csv')
    else:
        fixed = fixed_replays(frame, cfg, env, market, dest)
        same_returns(fixed[fixed.policy == 'original'], baseline[baseline.policy == 'original'], market + '/original')
        save_json(fixed_path, {'signature': signature, 'original_replay_verified': True})
    operations = pd.read_csv(main / 'base_operations.csv')
    prepared = {market: {'frame': frame, 'environment': env, 'directions': directions, 'views': {}, 'row_quarters': frame.date.dt.to_period('Q').astype(str).to_numpy()}}
    country = 'china' if plan['markets'][market]['country'] == 'cn' else 'us'
    search_cfg = ResidualTypedGPConfig(**main_protocol['gp_config'])
    # Only this isolated experiment process substitutes the search dependency.
    # The production source, published GP outputs and fingerprints stay intact.
    with patch.object(online, 'ProtectedResidualTypedGP', BudgetMatchedRandomSearch):
        result = online.run_country_online(country, {'markets': [market], 'config': cfg}, prepared, operations, dest, ResidualTypedSpace(), search_cfg)
    for name, table in result.items():
        table.to_csv(dest / (name + '.csv'), index=False)
    replay, _ = continuous_accounts(frame, cfg, directions, result['decisions'], market, ['original', 'market_state', 'residual_typed_gp'])
    same_returns(result['online_daily'], replay[replay.policy == 'residual_typed_gp'], market + '/random_search')
    random_daily = result['online_daily'].copy()
    random_daily['policy'] = 'random_search'
    daily = pd.concat([baseline, fixed[fixed.policy != 'original'], random_daily], ignore_index=True)
    daily['quarter'] = pd.to_datetime(daily.date).dt.to_period('Q').astype(str)
    daily.to_csv(dest / 'daily.csv', index=False)
    performance = pd.DataFrame([{'market': market, 'policy': p, **account_performance(part.sort_values('date'))} for p, part in daily.groupby('policy')])
    performance.to_csv(dest / 'performance.csv', index=False)
    quarterly = daily.groupby(['market', 'policy', 'quarter'], as_index=False).agg(return_=('net_return', compound))
    quarterly['partial_quarter'] = quarterly.quarter.isin(['2026Q2'] + (['2020Q3'] if market == 'star50' else []))
    quarterly.to_csv(dest / 'quarterly.csv', index=False)
    save_json(done, {'signature': signature, 'main_input_fingerprint': fingerprint, 'independent_replay_verified': True, 'random_config': asdict(search_cfg), 'random_budget': 12, 'fixed_conditions': CANDIDATES, 'status': 'completed'})
    print(performance[['policy', 'annual_return', 'net_total_return']].to_string(index=False), flush=True)


def summarize(output, markets):
    complete = [m for m in markets if (output / m / 'protocol.json').exists()]
    if not complete:
        return
    for name in ['performance', 'quarterly']:
        pd.concat([pd.read_csv(output / m / (name + '.csv')) for m in complete], ignore_index=True).to_csv(output / (name + '.csv'), index=False)
    perf = pd.read_csv(output / 'performance.csv')
    table = perf.pivot(index='market', columns='policy', values='annual_return') * 100
    lines = ['# 修复消融实验', '', '六个市场、41个基础因子，沿用主实验的日期、方向、费用与连续账户。年化收益单位为%。', '', '固定条件：分别将高／低流动性、高／低波动性贯穿全期，不按季度选择。四种都报告，不能用事后最好的一个冒充事前选择。', '', '直接搜索：与GP使用相同的合法公式、12个候选预算、四个起始式子、历史评分和部署门槛；另外8个式子提前随机抽取，不做遗传迭代。每季度使用自身真实账户的历史持仓状态来评分。', '', '| 市场 | 原始 | 季度更新B | 固定高流动性 | 固定低流动性 | 固定高波动 | 固定低波动 | 直接搜索 | GP |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    columns = ['original', 'market_state', 'fixed_liquidity_high_soft', 'fixed_liquidity_low_soft', 'fixed_volatility_high_soft', 'fixed_volatility_low_soft', 'random_search', 'residual_typed_gp']
    for market, row in table.iterrows():
        lines.append('| ' + market + ' | ' + ' | '.join(f'{row[c]:.3f}' for c in columns) + ' |')
    lines += ['', '全部收益、风险、费用和季度记录分别保存在 performance.csv、quarterly.csv 和逐市场 daily.csv；当前完成：' + ', '.join(complete) + '。']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markets', nargs='+')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    plan = json.loads((ROOT / 'configs/unified_benchmark.json').read_text())
    directions = json.loads((ROOT / 'runs/unified_six_markets/factor_directions.json').read_text())['directions']
    markets = args.markets or list(plan['markets'])
    if set(markets) - set(plan['markets']):
        parser.error('unknown market')
    output = ROOT / 'runs/repair_ablations'
    for market in markets:
        run_market(plan, market, directions, output / market, args.resume)
        summarize(output, list(plan['markets']))

if __name__ == '__main__':
    main()
