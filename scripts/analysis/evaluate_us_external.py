#!/usr/bin/env python3
"""Frozen cross-market stress test on the public Qlib US snapshot."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.config import Config
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator, portfolio, portfolio_metrics
from factor_repair.expressions import evaluate
from factor_repair.research_data import load_research_panel


ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / 'configs/factor_repair_us.json'
PROTOCOL = ROOT / 'configs/us_external_protocol.json'
OUTPUT = ROOT / 'runs/external_us_stress'
CANDIDATES = {
    'liquidity_high_soft': lambda factor: f'({factor}) * (1 + 0.5 * gt(liquidity, 0))',
    'liquidity_low_soft': lambda factor: f'({factor}) * (1 + 0.5 * lt(liquidity, 0))',
    'volatility_high_soft': lambda factor: f'({factor}) * (1 + 0.5 * gt(volatility, 0))',
    'volatility_low_soft': lambda factor: f'({factor}) * (1 + 0.5 * lt(volatility, 0))',
}


def compound(values: pd.Series | np.ndarray) -> float:
    return float(np.prod(1 + np.asarray(values, float)) - 1)


def quarter_index(value: str) -> int:
    period = pd.Period(value, freq='Q')
    return period.year * 4 + period.quarter


def quarter_slice(frame: pd.DataFrame, period: pd.Period) -> pd.DataFrame:
    start, end = period.start_time.normalize(), period.end_time.normalize()
    return frame[frame.date.between(start, end) & (frame.label_end <= end)].reset_index(drop=True)


def frozen_directions(cfg: Config, data_root: Path, market: str,
                      start: str, end: str) -> dict[str, int]:
    raw, provenance = load_research_panel(data_root, market, start, end)
    prepared = Panel.from_frame(raw, cfg, provenance).frame
    evaluator = Evaluator(Panel(prepared, {'calibration': prepared}, {}, provenance), cfg)
    result = {}
    for factor in cfg.factors:
        positive = evaluator.economic_score(factor, 'calibration')
        negative = evaluator.economic_score(f'0 - {factor}', 'calibration')
        result[factor] = (1 if positive[cfg.risk_adjusted_metric] >=
                          negative[cfg.risk_adjusted_metric] else -1)
    return result


def build_shadow_panel(cfg: Config, data_root: Path, markets: list[str],
                       directions: dict[str, dict[str, int]],
                       history_start: str, evaluation_end: str) -> tuple[pd.DataFrame, dict]:
    quarters = pd.period_range(history_start, evaluation_end, freq='Q')
    rows, prepared_markets = [], {}
    for market in markets:
        raw, provenance = load_research_panel(
            data_root, market, history_start, evaluation_end)
        prepared = Panel.from_frame(raw, cfg, provenance).frame
        prepared_markets[market] = (prepared, provenance)
        for period in quarters:
            current = quarter_slice(prepared, period)
            if current.date.nunique() < 10:
                continue
            evaluator = Evaluator(Panel(prepared, {'test': current}, {}, provenance), cfg)
            evaluator.set_factor_directions(directions[market])
            for factor in cfg.factors:
                base = compound(evaluator.pnl(factor, 'test').net_return)
                for candidate, expression_builder in CANDIDATES.items():
                    expression = expression_builder(factor)
                    repaired = compound(evaluator.pnl(expression, 'test').net_return)
                    rows.append({
                        'market': market, 'quarter': str(period),
                        'quarter_index': quarter_index(str(period)),
                        'factor': factor, 'candidate': candidate,
                        'expression': expression, 'test_gain': repaired - base,
                    })
            print(f'shadow {market} {period}', flush=True)
    panel = pd.DataFrame(rows).sort_values(
        ['quarter_index', 'market', 'factor', 'candidate']).reset_index(drop=True)
    return panel, prepared_markets


def weighted_moments(frame: pd.DataFrame, keys: list[str], prefix: str) -> pd.DataFrame:
    work = frame.copy()
    work['wg'] = work.weight * work.test_gain
    work['ws'] = work.weight * work.test_gain.pow(2)
    work['ww'] = work.weight * (work.test_gain > 0)
    out = work.groupby(keys, as_index=False)[['weight', 'wg', 'ws', 'ww']].sum()
    out[prefix + 'n'] = out.weight
    out[prefix + 'mean'] = out.wg / out.weight
    out[prefix + 'win'] = out.ww / out.weight
    out[prefix + 'variance'] = (out.ws / out.weight - out[prefix + 'mean'].pow(2)).clip(lower=0)
    return out.drop(columns=['weight', 'wg', 'ws', 'ww'])


def causal_decisions(panel: pd.DataFrame, markets: list[str], factors: list[str],
                     evaluation_start: str, protocol: dict) -> pd.DataFrame:
    settings = protocol['selector']
    evaluation_index = quarter_index(str(pd.Period(evaluation_start, freq='Q')))
    decisions = []
    for current_index in sorted(panel.loc[panel.quarter_index >= evaluation_index,
                                           'quarter_index'].unique()):
        current = panel[panel.quarter_index == current_index]
        history = panel[panel.quarter_index < current_index]
        # Both universes share country, calendar and many securities. Average
        # them before inference so one US shock contributes one observation.
        history = history.groupby(
            ['quarter_index', 'quarter', 'factor', 'candidate'], as_index=False
        ).test_gain.mean()
        history['weight'] = np.exp(
            -(current_index - history.quarter_index) / settings['decay_quarters'])
        relation = weighted_moments(history, ['factor', 'candidate'], '')
        global_prior = weighted_moments(history, ['candidate'], 'global_')
        values = relation.merge(global_prior, on='candidate', how='left')
        denominator = values.n + settings['prior_strength']
        values['predicted_mean'] = (
            values.n * values['mean'] +
            settings['prior_strength'] * values.global_mean) / denominator
        values['predicted_probability'] = (
            values.n * values.win +
            settings['prior_strength'] * values.global_win) / denominator
        pooled_variance = (
            values.n * values.variance +
            settings['prior_strength'] * values.global_variance) / denominator
        values['score'] = values.predicted_mean - settings['uncertainty_penalty'] * np.sqrt(
            pooled_variance / denominator)
        best = values.loc[values.groupby('factor').score.idxmax()].copy()
        best = best.sort_values(['score', 'factor'], ascending=[False, True])
        if settings['require_positive_predicted_mean']:
            best = best[best.predicted_mean > 0]
        selected = best.head(settings['top_k']).set_index('factor')
        quarter = current.quarter.iloc[0]
        for market in markets:
            for factor in factors:
                if factor in selected.index:
                    item = selected.loc[factor]
                    candidate = str(item.candidate)
                    expression = CANDIDATES[candidate](factor)
                    realized = float(current[
                        (current.market == market) & (current.factor == factor) &
                        (current.candidate == candidate)].test_gain.iloc[0])
                    decisions.append({
                        'market': market, 'quarter': quarter, 'factor': factor,
                        'candidate': candidate, 'expression': expression,
                        'score': float(item.score),
                        'predicted_mean': float(item.predicted_mean),
                        'predicted_probability': float(item.predicted_probability),
                        'realized_shadow_gain': realized,
                        'history_max_quarter_index': int(history.quarter_index.max()),
                        'decision_quarter_index': int(current_index),
                    })
                else:
                    decisions.append({
                        'market': market, 'quarter': quarter, 'factor': factor,
                        'candidate': 'original', 'expression': factor,
                        'score': 0.0, 'predicted_mean': 0.0,
                        'predicted_probability': .5, 'realized_shadow_gain': 0.0,
                        'history_max_quarter_index': int(history.quarter_index.max()),
                        'decision_quarter_index': int(current_index),
                    })
    result = pd.DataFrame(decisions).sort_values(
        ['market', 'quarter', 'factor']).reset_index(drop=True)
    if not (result.history_max_quarter_index < result.decision_quarter_index).all():
        raise AssertionError('External selector leaked current outcomes')
    changed = result[result.candidate != 'original']
    if (changed.groupby(['market', 'quarter']).size() > settings['top_k']).any():
        raise AssertionError('External selector exceeded repair budget')
    pivot = result.pivot(index=['quarter', 'factor'], columns='market', values='candidate')
    if pivot.isna().any().any() or pivot.nunique(axis=1).ne(1).any():
        raise AssertionError('Clustered US decisions differ across overlapping universes')
    return result


def average_accounts(accounts: list[pd.DataFrame]) -> pd.DataFrame:
    columns = ['net_return', 'benchmark_return', 'excess_return', 'turnover',
               'cost', 'cash_weight', 'stale_weight']
    return pd.DataFrame({name: pd.concat(
        [account[name] for account in accounts], axis=1).mean(axis=1)
        for name in columns})


def return_metrics(net_return: pd.Series, benchmark_return: pd.Series) -> dict[str, float]:
    net = net_return.to_numpy(float)
    benchmark = benchmark_return.to_numpy(float)
    wealth = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    excess = net - benchmark
    return {
        'net_total_return': float(wealth[-1] - 1),
        'annual_return': float(wealth[-1] ** (252 / len(net)) - 1),
        'sharpe': float(net.mean() / net.std(ddof=1) * np.sqrt(252)),
        'information_ratio': float(excess.mean() / excess.std(ddof=1) * np.sqrt(252)),
        'max_drawdown': float(np.max(1 - wealth / peak)),
    }


def continuous_market(cfg: Config, market: str, prepared: pd.DataFrame,
                      provenance: dict, directions: dict[str, int],
                      decisions: pd.DataFrame, evaluation_start: str,
                      evaluation_end: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    end = pd.Timestamp(evaluation_end)
    frame = prepared[
        prepared.date.between(evaluation_start, evaluation_end) &
        (prepared.label_end <= end)].reset_index(drop=True)
    evaluator = Evaluator(Panel(prepared, {'test': frame}, {}, provenance), cfg)
    evaluator.set_factor_directions(directions)
    env = evaluator.env('test')
    row_quarters = frame.date.dt.to_period('Q').astype(str).to_numpy()
    market_decisions = decisions[decisions.market == market].set_index(['quarter', 'factor'])
    original_accounts, repaired_accounts, factor_rows = [], [], []
    for factor in cfg.factors:
        base_signal = evaluate(factor, env)
        repaired_signal = base_signal.copy()
        for quarter in sorted(set(row_quarters)):
            decision = market_decisions.loc[(quarter, factor)]
            if decision.candidate != 'original':
                mask = row_quarters == quarter
                candidate_signal = evaluate(decision.expression, env)
                repaired_signal[mask] = candidate_signal[mask]
        original = portfolio(frame, base_signal, cfg)
        repaired = portfolio(frame, repaired_signal, cfg)
        original_accounts.append(original)
        repaired_accounts.append(repaired)
        account_quarters = pd.DatetimeIndex(original.index).to_period('Q').astype(str)
        for quarter in sorted(set(account_quarters)):
            mask = account_quarters == quarter
            factor_rows.append({
                'market': market, 'quarter': quarter, 'factor': factor,
                'candidate': market_decisions.loc[(quarter, factor)].candidate,
                'original_return': compound(original.net_return.to_numpy()[mask]),
                'repaired_return': compound(repaired.net_return.to_numpy()[mask]),
            })
    original = average_accounts(original_accounts)
    repaired = average_accounts(repaired_accounts)
    original_metrics = portfolio_metrics(original, cfg)
    repaired_metrics = portfolio_metrics(repaired, cfg)
    performance = {'market': market, **{f'original_{k}': v for k, v in original_metrics.items()},
                   **{f'repaired_{k}': v for k, v in repaired_metrics.items()}}
    for key in original_metrics:
        if isinstance(original_metrics[key], (int, float, np.integer, np.floating)):
            performance[f'{key}_delta'] = repaired_metrics[key] - original_metrics[key]
    daily = pd.DataFrame({
        'date': original.index.to_numpy(), 'market': market,
        'original_return': original.net_return.to_numpy(),
        'repaired_return': repaired.net_return.to_numpy(),
        'benchmark_return': repaired.benchmark_return.to_numpy(),
    })
    factors = pd.DataFrame(factor_rows)
    factors['gain'] = factors.repaired_return - factors.original_return
    return performance, daily, factors


def main() -> int:
    specification = json.loads(SPEC.read_text())
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['status'] != 'frozen_before_us_performance_evaluation':
        raise ValueError('US protocol is not frozen')
    cfg = Config(**specification['config'])
    markets = protocol['markets']
    data_root = ROOT / specification['data_root']
    calibration_start, calibration_end = protocol['factor_direction_calibration']
    history_start, _ = protocol['online_history_warmup']
    evaluation_start, evaluation_end = protocol['evaluation']
    directions = {
        market: frozen_directions(cfg, data_root, market,
                                  calibration_start, calibration_end)
        for market in markets
    }
    shadow, prepared = build_shadow_panel(
        cfg, data_root, markets, directions, history_start, evaluation_end)
    decisions = causal_decisions(
        shadow, markets, list(cfg.factors), evaluation_start, protocol)
    performances, daily_parts, factor_parts = [], [], []
    for market in markets:
        result, daily, factors = continuous_market(
            cfg, market, *prepared[market], directions[market], decisions,
            evaluation_start, evaluation_end)
        performances.append(result); daily_parts.append(daily); factor_parts.append(factors)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shadow.to_csv(OUTPUT / 'candidate_shadow_quarterly.csv', index=False, float_format='%.10f')
    decisions.to_csv(OUTPUT / 'decisions.csv', index=False, float_format='%.10f')
    pd.DataFrame(performances).to_csv(OUTPUT / 'performance.csv', index=False, float_format='%.10f')
    daily = pd.concat(daily_parts, ignore_index=True)
    daily.to_csv(OUTPUT / 'daily.csv', index=False, float_format='%.10f')
    combined = daily.groupby('date', as_index=False)[
        ['original_return', 'repaired_return', 'benchmark_return']].mean()
    combined_original = return_metrics(
        combined.original_return, combined.benchmark_return)
    combined_repaired = return_metrics(
        combined.repaired_return, combined.benchmark_return)
    combined_performance = {
        'market': 'us_equal_weight', 'original': combined_original,
        'repaired': combined_repaired,
        'delta': {key: combined_repaired[key] - combined_original[key]
                  for key in combined_original},
    }
    (OUTPUT / 'combined_performance.json').write_text(
        json.dumps(combined_performance, indent=2) + '\n')
    factors = pd.concat(factor_parts, ignore_index=True)
    factors.to_csv(OUTPUT / 'factor_quarterly.csv', index=False, float_format='%.10f')
    quarterly = daily.assign(quarter=pd.to_datetime(daily.date).dt.to_period('Q').astype(str)).groupby(
        ['market', 'quarter'], as_index=False).agg(
            original_return=('original_return', compound),
            repaired_return=('repaired_return', compound))
    quarterly['gain'] = quarterly.repaired_return - quarterly.original_return
    quarterly.to_csv(OUTPUT / 'portfolio_quarterly.csv', index=False, float_format='%.10f')
    summary = {
        'status': 'external_stress_not_confirmatory',
        'protocol': str(PROTOCOL.relative_to(ROOT)),
        'markets': markets, 'factors': len(cfg.factors),
        'quarters': int(quarterly.quarter.nunique()),
        'winning_market_quarters': int((quarterly.gain > 0).sum()),
        'market_quarters': len(quarterly),
        'mean_market_quarter_gain': float(quarterly.gain.mean()),
        'changed_decisions': int((decisions.candidate != 'original').sum() / len(markets)),
        'decision_opportunities': int(len(decisions) / len(markets)),
        'changed_shadow_success': float((decisions.loc[
            decisions.candidate != 'original', 'realized_shadow_gain'] > 0).mean()),
        'combined_net_total_return_delta': combined_performance['delta']['net_total_return'],
        'combined_information_ratio_delta': combined_performance['delta']['information_ratio'],
    }
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(performances)[[
        'market', 'original_net_total_return', 'repaired_net_total_return',
        'net_total_return_delta', 'original_information_ratio',
        'repaired_information_ratio', 'information_ratio_delta']].to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
