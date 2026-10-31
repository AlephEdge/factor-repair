import json

import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import DataProvider
from factor_repair.execution import average_long_only_portfolios
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals


@pytest.fixture
def study(tmp_path):
    dates = pd.bdate_range('2024-03-20', periods=18)
    frame = pd.DataFrame([(date, f'S{i}') for date in dates for i in range(6)],
                         columns=['date', 'asset'])
    frame['feature_date'] = frame.date-pd.offsets.BDay(1)
    frame['label_end'] = frame.date+pd.offsets.BDay(1)
    frame['A'] = np.tile(np.linspace(-1, 1, 6), len(dates))
    frame['D'] = -frame.A
    frame['context'] = .2
    frame['eligible'] = True
    frame['can_buy'] = True
    frame['can_sell'] = True
    frame['stale_mark'] = False
    frame['label_valid'] = True
    frame['target'] = np.tile([-.01, .02, -.02, .01, .03, -.03], len(dates))
    frame['mark_return'] = frame.target
    frame['benchmark_return'] = .001
    # A holding becomes ineligible and temporarily cannot be sold; retain marks.
    frame.loc[(frame.asset == 'S5') & frame.date.between(dates[5], dates[9]), 'eligible'] = False
    frame.loc[(frame.asset == 'S5') & frame.date.between(dates[5], dates[7]), 'can_sell'] = False
    # This stock remains eligible even though its future training label is invalid.
    frame.loc[(frame.asset == 'S4') & (frame.date == dates[4]), 'label_valid'] = False
    folder = tmp_path/'data/test/panels/m'
    folder.mkdir(parents=True)
    frame.to_parquet(folder/'panel-2024.parquet', index=False)
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/unified_benchmark.json').write_text(json.dumps({
        'data_root': 'data/test', 'markets': {'m': {'size': 6}},
        'top_fraction': .3, 'daily_drop_fraction_of_holdings': .5,
        'buy_cost_bps': 5, 'sell_cost_bps': 15}))
    (tmp_path/'configs/factor_repair_us.json').write_text(json.dumps({'config': {
        'factors': {'A': 'factor A', 'D': 'factor D'}, 'features': {'context': 'observed context'}}}))
    return DataProvider(tmp_path), frame


def test_provider_separates_observations_and_settled_labels(study):
    provider, frame = study
    data = provider.load('m', factors=['A'], features=[])
    assert set(data.observations) == {'date', 'asset', 'feature_date', 'eligible', 'A'}
    assert len(data.observations) == len(frame)
    assert (data.observations.A == frame.A).all()
    cutoff = pd.Timestamp('2024-03-29')
    fitted = data.supervised(cutoff)
    assert (fitted.label_end < cutoff).all()
    assert fitted.label_valid.all() and fitted.eligible.all()
    assert (data.observations.date == cutoff).any()
    np.testing.assert_array_equal(data.original_signals(directions={'A': -1, 'D': 1}).A, -frame.A)
    with pytest.raises(ValueError, match='Unknown'):
        provider.load('m', features=['target'])


def test_provider_exposes_additional_source_tables_with_provenance(study):
    provider, _ = study
    path = provider.root/'data/additional.csv'
    pd.DataFrame({'date': ['2020-01-01'], 'value': [3]}).to_csv(path, index=False)
    table, record = provider.source_table('additional.csv')
    assert table.value.iloc[0] == 3
    assert record['path'] == 'data/additional.csv'
    assert len(record['sha256']) == 64
    with pytest.raises(ValueError, match='common data'):
        provider.source_table('../outside.csv')


def test_any_method_and_different_signal_counts_share_execution(study):
    provider, _ = study
    data = provider.load('m')
    settings = ExecutionSettings.from_plan(provider.plan, 'm')
    original = data.original_signals()
    renamed = original[['date', 'asset', 'A']].rename(columns={'A': 'free_name'})
    result = evaluate_signals(data.execution,
        {'two_factors': original.sample(frac=1, random_state=3), 'one_signal': renamed}, settings)
    one = result.daily[result.daily.method == 'one_signal'].set_index('date')
    expected = average_long_only_portfolios(data.execution, original.A.to_numpy(), settings)
    np.testing.assert_allclose(one.net_return, expected.net_return, atol=1e-14)
    assert result.performance.set_index('method').signals.to_dict() == {'two_factors': 2, 'one_signal': 1}
    assert result.prediction.empty
    assert set(result.protocol['signals']) == {'two_factors', 'one_signal'}
    np.testing.assert_allclose(one.gross_return-one.net_return, one.cost, atol=1e-16)


def test_missing_scores_for_eligible_stocks_rejected_even_with_invalid_label(study):
    provider, frame = study
    data = provider.load('m', factors=['A'], features=[])
    scores = data.original_signals()
    missing = frame.index[~frame.label_valid][0]
    with pytest.raises(ValueError, match='eligible'):
        evaluate_signals(data.execution, {'method': scores.drop(index=missing)},
                         ExecutionSettings(2, 1), outcomes=data.outcomes)


def test_inactive_predictions_can_be_omitted_but_valuation_rows_cannot(study):
    provider, frame = study
    data = provider.load('m', factors=['A'], features=[])
    scores = data.original_signals()
    settings = ExecutionSettings(2, 1)
    full = evaluate_signals(data.execution, {'m': scores}, settings)
    sparse = evaluate_signals(data.execution, {'m': scores[data.observations.eligible]}, settings)
    np.testing.assert_array_equal(full.daily.net_return, sparse.daily.net_return)
    with pytest.raises(ValueError, match='stock union'):
        evaluate_signals(data.execution.drop(index=frame.index[~frame.eligible][0]),
                         {'m': scores}, settings)


def test_evaluation_rejects_key_and_benchmark_errors(study):
    provider, _ = study
    data = provider.load('m', factors=['A'], features=[])
    scores = data.original_signals()
    settings = ExecutionSettings(2, 1)
    with pytest.raises(ValueError, match='duplicate'):
        evaluate_signals(data.execution, {'m': pd.concat([scores, scores.iloc[:1]])}, settings)
    extra = scores.copy()
    extra.loc[0, 'asset'] = 'UNKNOWN'
    with pytest.raises(ValueError, match='outside'):
        evaluate_signals(data.execution, {'m': extra}, settings)
    bad = data.execution.copy()
    bad.loc[0, 'benchmark_return'] += .01
    with pytest.raises(ValueError, match='Benchmark'):
        evaluate_signals(bad, {'m': scores}, settings)


def test_settlement_cutoff_excludes_dates_not_individual_stocks(study):
    provider, frame = study
    data = provider.load('m', factors=['A'], features=[])
    cutoff = frame.date.max()
    result = evaluate_signals(data.execution, {'m': data.original_signals()},
        ExecutionSettings(2, 1), outcomes=data.outcomes, settled_through=cutoff)
    assert result.daily.date.max() < cutoff
    assert result.protocol['stock_union'] == 6
    assert not result.prediction.empty
    scores = data.original_signals()
    # A method need not produce predictions for an intentionally excluded tail.
    trimmed = evaluate_signals(data.execution, {'m': scores[scores.date < cutoff]},
        ExecutionSettings(2, 1), outcomes=data.outcomes, settled_through=cutoff)
    np.testing.assert_array_equal(trimmed.daily.net_return, result.daily.net_return)
    with pytest.raises(ValueError, match='cutoff requires'):
        evaluate_signals(data.execution, {'m': data.original_signals()},
                         ExecutionSettings(2, 1), settled_through=cutoff)


def test_settlement_cannot_silently_skip_a_holding_valuation_date(study):
    provider, _ = study
    data = provider.load('m', factors=['A'], features=[])
    outcomes = data.outcomes.copy()
    outcomes.loc[0, 'label_end'] = data.observations.date.max()+pd.Timedelta(days=10)
    with pytest.raises(ValueError, match='interior'):
        evaluate_signals(data.execution, {'m': data.original_signals()},
            ExecutionSettings(2, 1), outcomes=outcomes,
            settled_through=data.observations.date.max())


def test_risk_free_setting_changes_sharpe_not_trading(study):
    provider, _ = study
    data = provider.load('m', factors=['A'], features=[])
    signals = {'m': data.original_signals()}
    zero = evaluate_signals(data.execution, signals, ExecutionSettings(2, 1))
    positive = evaluate_signals(data.execution, signals,
        ExecutionSettings(2, 1, risk_free_annual_rate=.05))
    np.testing.assert_array_equal(zero.daily.net_return, positive.daily.net_return)
    assert positive.performance.sharpe.iloc[0] < zero.performance.sharpe.iloc[0]
    assert positive.performance.max_drawdown.iloc[0] >= 0


def test_optional_signal_accounts_preserve_aggregate_and_continuous_execution(study):
    provider,_=study
    data=provider.load('m',factors=['A','D'],features=[])
    settings=ExecutionSettings(2,1)
    signals={'both':data.original_signals(directions={'A':1,'D':1})}
    plain=evaluate_signals(data.execution,signals,settings)
    detailed=evaluate_signals(data.execution,signals,settings,include_signal_accounts=True)
    pd.testing.assert_frame_equal(plain.daily,detailed.daily)
    pd.testing.assert_frame_equal(plain.performance,detailed.performance)
    assert plain.signal_daily.empty and plain.signal_performance.empty
    fields=['net_return','cost','turnover','cash_weight','stale_weight','blocked_buy','blocked_sell']
    means=detailed.signal_daily.groupby('date')[fields].mean()
    expected=detailed.daily.set_index('date')[fields]
    pd.testing.assert_frame_equal(means,expected)
    for signal in ['A','D']:
        one=evaluate_signals(data.execution,{'one':signals['both'][['date','asset',signal]]},settings)
        actual=detailed.signal_daily[detailed.signal_daily.signal.eq(signal)].sort_values('date')
        np.testing.assert_allclose(actual.net_return,one.daily.net_return,rtol=0,atol=1e-14)
        metrics=detailed.signal_performance.set_index('signal').loc[signal]
        assert metrics.net_total_return==pytest.approx(one.performance.net_total_return.iloc[0])
        assert metrics.max_drawdown==pytest.approx(one.performance.max_drawdown.iloc[0])
