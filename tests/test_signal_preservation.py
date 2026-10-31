"""Scientific invariants for original-signal preservation, without any models."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from scripts.report_signal_preservation import preservation_daily, summarize_daily, group_summary


def fixture(values):
    values = np.asarray(values, dtype=float)
    dates, stocks = values.shape
    observations = pd.DataFrame(dict(date=np.repeat(pd.date_range('2024-01-01', periods=dates), stocks),
        asset=np.tile([f's{i}' for i in range(stocks)], dates), eligible=True, A=values.ravel()))
    signal = observations[['date', 'asset', 'A']].copy()
    return observations, signal


def measure(observations, signal, direction=1):
    return preservation_daily(observations, signal, factors=['A'], directions={'A': direction})


def test_identity_and_positive_monotone_transform():
    observations, signal = fixture([[-3, -2, -1, 0, 1, 2, 3]])
    assert measure(observations, signal).rank_correlation.iloc[0] == pytest.approx(1)
    signal['A'] = 2.5*signal.A+8
    assert measure(observations, signal).rank_correlation.iloc[0] == pytest.approx(1)
    signal['A'] = np.exp(signal.A)
    assert measure(observations, signal).rank_correlation.iloc[0] == pytest.approx(1)


def test_reversal_and_original_orientation_are_not_clamped():
    observations, signal = fixture([[1, 2, 3, 4, 5, 6]])
    signal['A'] *= -1
    assert measure(observations, signal).rank_correlation.iloc[0] == pytest.approx(-1)
    assert measure(observations, signal, direction=-1).rank_correlation.iloc[0] == pytest.approx(1)


def test_independent_permutation_has_near_zero_expected_preservation():
    rng = np.random.default_rng(351)
    values = np.tile(np.arange(100), (100, 1))
    observations, signal = fixture(values)
    signal['A'] = np.concatenate([rng.permutation(row) for row in values])
    assert abs(measure(observations, signal).rank_correlation.mean()) < .025


def test_average_ties_agrees_with_scipy_and_exactly_preserves_ties():
    observations, signal = fixture([[1, 1, 2, 3, 3, 3, 4]])
    assert measure(observations, signal).rank_correlation.iloc[0] == pytest.approx(1)
    signal['A'] = [1, 2, 2, 4, 3, 3, 4]
    expected = spearmanr(observations.A, signal.A).statistic
    assert measure(observations, signal).rank_correlation.iloc[0] == pytest.approx(expected)


def test_constants_are_undefined_and_coverage_is_explicit():
    observations, signal = fixture([[0, 0, 0, 0, 0], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5]])
    signal.loc[5:9, 'A'] = 0
    daily = measure(observations, signal)
    assert daily.status.tolist() == ['constant_both', 'constant_final', 'valid']
    assert daily.rank_correlation.isna().tolist() == [True, True, False]
    factors, summary = summarize_daily(daily, market='test', method='test', version='test', factors=['A'])
    assert factors.rank_correlation.iloc[0] == pytest.approx(1)
    assert summary['rank_correlation'] == pytest.approx(1)
    assert summary['valid_day_count'] == 1
    assert summary['undefined_day_count'] == 2
    assert summary['coverage'] == pytest.approx(1/3)
    assert summary['constant_original_day_count'] == 1
    assert summary['constant_final_day_count'] == 2


def test_keyed_alignment_and_duplicate_or_missing_keys():
    observations, signal = fixture([[1, 2, 3, 4, 5, 6]])
    shuffled = signal.sample(frac=1, random_state=4).reset_index(drop=True)
    assert measure(observations, shuffled).rank_correlation.iloc[0] == pytest.approx(1)
    with pytest.raises(ValueError, match='exactly the observation keys'):
        measure(observations, signal.iloc[:-1])
    with pytest.raises(ValueError, match='unique'):
        measure(observations, pd.concat([signal.iloc[:-1], signal.iloc[[0]]]))


def test_eligibility_only_no_future_label_valid_filter():
    observations, signal = fixture([[1, 2, 3, 4, 5, 6]])
    observations['label_valid'] = False
    observations['target'] = np.nan
    observations.loc[5, 'eligible'] = False
    signal.loc[5, 'A'] = -999
    daily = measure(observations, signal)
    assert daily.eligible_stock_count.iloc[0] == 5
    assert daily.rank_correlation.iloc[0] == pytest.approx(1)
    observations.loc[4, 'eligible'] = False
    daily = measure(observations, signal)
    assert daily.status.iloc[0] == 'insufficient_stocks'
    assert np.isnan(daily.rank_correlation.iloc[0])


def test_factor_first_and_equal_market_aggregation():
    daily = pd.DataFrame(dict(date=pd.to_datetime(['2024-01-01', '2024-01-02']*2),
        factor=['A', 'A', 'B', 'B'], rank_correlation=[1., 1., -1., np.nan],
        eligible_stock_count=5, paired_stock_count=5,
        constant_original=[False, False, False, True],
        constant_final=False, status=['valid', 'valid', 'valid', 'constant_original']))
    factors, summary = summarize_daily(daily, market='m1', method='test', version='test', factors=['A', 'B'])
    assert summary['rank_correlation'] == pytest.approx(0)
    assert summary['valid_factor_count'] == 2
    summary2 = dict(summary, market='m2', rank_correlation=1.)
    grouped = group_summary(pd.DataFrame([summary, summary2]), {'All': ['m1', 'm2']})
    assert grouped.rank_correlation.iloc[0] == pytest.approx(.5)


def test_all_undefined_factors_remain_undefined():
    observations, signal = fixture([[1, 1, 1, 1, 1]])
    _, summary = summarize_daily(measure(observations, signal), market='test', method='test', version='test', factors=['A'])
    assert np.isnan(summary['rank_correlation'])
    assert summary['valid_factor_count'] == 0
    assert summary['total_factor_count'] == 1


def test_constant_original_and_variable_final_remains_undefined():
    observations, signal = fixture([[0, 0, 0, 0, 0, 0]])
    signal['A'] = np.arange(6)
    daily = measure(observations, signal)
    assert daily.status.iloc[0] == 'constant_original'
    assert np.isnan(daily.rank_correlation.iloc[0])
    assert daily.constant_original.iloc[0]
    assert not daily.constant_final.iloc[0]
