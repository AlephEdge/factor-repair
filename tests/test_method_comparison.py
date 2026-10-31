import numpy as np
import pandas as pd
import pytest

from factor_repair.method_comparison import (
    condition_signals, native_signals, permuted_observations, summarize,
)
from factor_repair.methods.decision_focused import predict


def observations():
    table = pd.DataFrame([(date, f'S{i}') for date in pd.bdate_range('2024-01-02', periods=3)
                          for i in range(16)], columns=['date', 'asset'])
    table['eligible'] = True
    table['A'] = np.tile(np.arange(16)/16, 3)
    table['D'] = -table.A
    table['liquidity'] = np.tile(np.r_[np.ones(8), -np.ones(8)], 3)
    table['volatility'] = np.tile(np.r_[np.ones(4), -np.ones(4), np.ones(4), -np.ones(4)], 3)
    table['regime'] = .1
    return table


def test_permutation_preserves_joint_factor_structure_and_observed_context():
    table = observations()
    shuffled = permuted_observations(table, ['A', 'D'], 0)
    np.testing.assert_array_equal(shuffled.D, -shuffled.A)
    np.testing.assert_array_equal(shuffled.liquidity, table.liquidity)
    np.testing.assert_array_equal(shuffled.volatility, table.volatility)
    assert not np.array_equal(shuffled.A, table.A)
    pd.testing.assert_frame_equal(shuffled, permuted_observations(table, ['A', 'D'], 0))


def test_condition_zero_choice_and_decision_zero_parameters_reproduce_A():
    table = observations()
    factors, directions = ['A', 'D'], {'A': 1, 'D': -1}
    a = native_signals(table, factors, directions)
    b = condition_signals(table, factors, directions,
        pd.DataFrame({'quarter': ['2024Q1'], 'candidate': ['original']}))
    pd.testing.assert_frame_equal(a, b)
    c = predict({'theta': np.zeros(6), 'scale': 1.}, table,
                factors=factors, directions=directions)
    pd.testing.assert_frame_equal(a, c)


def test_grouped_bar_statistic_uses_same_paired_daily_returns(tmp_path):
    dest = tmp_path/'markets/m'
    dest.mkdir(parents=True)
    rows = []
    for name, value in [('original', .01), ('permuted_original', .015),
                        ('method', .03), ('permuted_method', .025)]:
        for date in pd.bdate_range('2024-01-01', periods=3):
            rows.append(dict(market='m', method=name, date=date, net_return=value))
    pd.DataFrame(rows).to_csv(dest/'daily.csv', index=False)
    pd.DataFrame({'method': ['method']}).to_csv(dest/'performance.csv', index=False)
    pd.DataFrame({'method': ['method']}).to_csv(dest/'prediction.csv', index=False)
    summarize(tmp_path, ['m'], ['method'])
    value = pd.read_csv(tmp_path/'comparison.csv').iloc[0]
    assert value.real_gain_pp == pytest.approx(.02*252*100)
    assert value.permuted_gain_pp == pytest.approx(.01*252*100)
    assert value.repair_dependence_pp == pytest.approx(.01*252*100)


def test_explicit_condition_implementation_is_fitted_and_source_changes_invalidate_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from factor_repair import method_comparison as study

    source = tmp_path/'condition.py'
    source.write_text('version = 1\n')
    data = SimpleNamespace(market='m', factors={'A': 'original'}, provenance={'rows': 1})
    provider = SimpleNamespace(root=tmp_path, load=lambda *args, **kwargs: data,
        plan={'markets': {'m': {'size': 10}}, 'top_fraction': .2,
              'daily_drop_fraction_of_holdings': .1, 'buy_cost_bps': 5., 'sell_cost_bps': 15.})
    implementation = SimpleNamespace(__file__=str(source), fit=Mock(return_value={'fitted': True}))
    monkeypatch.setattr(study, 'method_module', lambda plan, name: implementation)
    monkeypatch.setattr(study, '_sources', lambda *args: [])
    monkeypatch.setattr(study, 'subset', lambda *args: data)
    plan = dict(training_market='m', train=['2019-01-01', '2022-12-31'],
        validation=['2023-01-01', '2023-12-31'], methods=['condition'], seed=7,
        method_modules={'condition': 'independent_condition'})
    result, factors = study.fitted_models(provider, plan, tmp_path/'run', {'A': 1})
    assert factors == ['A'] and result['condition'][1] == {'fitted': True}
    assert implementation.fit.call_count == 1
    study.fitted_models(provider, plan, tmp_path/'run', {'A': 1})
    assert implementation.fit.call_count == 1
    source.write_text('version = 2\n')
    study.fitted_models(provider, plan, tmp_path/'run', {'A': 1})
    assert implementation.fit.call_count == 2


def test_reordered_outcomes_keep_keyed_subset_and_prediction_summary():
    from types import SimpleNamespace
    from factor_repair.method_comparison import subset, prediction_summary
    from factor_repair.data_provider import ResearchData
    table = observations()
    labels = table[['date', 'asset']].assign(target=table.A, label_valid=True,
        label_end=table.date+pd.Timedelta(days=1)).iloc[::-1].reset_index(drop=True)
    data = ResearchData('m', table, labels, table[['date', 'asset']].iloc[::-1],
                        {'A': 'original'}, {}, {})
    reduced = subset(data, table.date.min(), table.date.min())
    assert set(reduced.outcomes.date) == {table.date.min()}
    assert set(reduced.execution.date) == {table.date.min()}
    result = prediction_summary(data, table[['date', 'asset', 'A']], 'm')
    assert result.rank_ic.iloc[0] == pytest.approx(1.)
