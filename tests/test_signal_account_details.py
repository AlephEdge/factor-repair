from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_repair.execution import (
    average_long_only_portfolios,
    long_only_portfolio,
)


@pytest.fixture
def account_case():
    dates = pd.bdate_range('2024-03-26', periods=8)
    frame = pd.DataFrame(
        [(date, asset) for date in dates for asset in ['A', 'B', 'C', 'D']],
        columns=['date', 'asset'],
    )
    frame['eligible'] = True
    frame['can_buy'] = True
    frame['can_sell'] = True
    frame['stale_mark'] = False
    frame['mark_return'] = np.tile([.02, -.01, .03, -.02], len(dates))
    frame['benchmark_return'] = np.repeat(
        [.001, -.002, .003, .002, -.001, .001, -.002, .002], 4)
    # An existing holding keeps its marks while membership and sales are blocked.
    locked = (frame.asset == 'A') & frame.date.isin(dates[1:4])
    frame.loc[locked, ['eligible', 'can_sell']] = False
    frame.loc[locked, 'stale_mark'] = True
    frame.loc[(frame.asset == 'D') & (frame.date == dates[0]), 'can_buy'] = False
    frame.loc[(frame.asset == 'B') & (frame.date == dates[2]), 'can_buy'] = False
    signals = np.asarray([
        np.tile([4., 3., 2., 1.], len(dates)),
        np.tile([1., 2., 3., 4.], len(dates)),
        np.asarray([
            [0., 0., 0., 0.],
            [1., 4., 3., 2.],
            [1., 3., 2., 4.],
            [4., 3., 2., 1.],
            [1., 2., 3., 4.],
            [4., 3., 2., 1.],
            [1., 4., 2., 3.],
            [3., 1., 4., 2.],
        ]).ravel(),
    ])
    settings = SimpleNamespace(
        topk=2, n_drop=1, investment_fraction=.85,
        buy_cost_bps=7., sell_cost_bps=19.,
    )
    return frame, signals, settings


def test_account_details_are_opt_in_and_leave_default_values_unchanged(account_case):
    frame, signals, settings = account_case
    default = average_long_only_portfolios(frame, signals, settings)
    explicit_default = average_long_only_portfolios(
        frame, signals, settings, return_individual_accounts=False)
    detailed = average_long_only_portfolios(
        frame, signals, settings, return_individual_accounts=True)

    assert default.attrs == explicit_default.attrs == {}
    assert set(detailed.attrs) == {'individual_accounts'}
    pd.testing.assert_frame_equal(default, explicit_default, check_exact=True)
    pd.testing.assert_frame_equal(default, detailed, check_exact=True)
    assert list(default.columns) == [
        'net_return', 'benchmark_return', 'excess_return', 'turnover', 'cost',
        'cash_weight', 'stale_weight', 'blocked_buy', 'blocked_sell',
    ]
    individual = detailed.attrs['individual_accounts']
    assert individual.index.names == ['date', 'account']
    assert list(individual.columns) == list(default.columns)
    assert individual.index.is_unique
    assert len(individual) == frame.date.nunique() * len(signals)
    np.testing.assert_array_equal(
        individual.index.get_level_values('account').unique(), np.arange(len(signals)))
    pd.testing.assert_frame_equal(
        individual.groupby(level='date').mean(), default,
        atol=2e-15, rtol=1e-13,
    )


@pytest.mark.parametrize('use_initial_states', [False, True])
def test_individual_accounts_match_scalar_execution_with_locks_and_costs(
        account_case, use_initial_states):
    frame, signals, settings = account_case
    states = ([
        {'cash': .2, 'positions': {'A': .8}},
        {'cash': .3, 'positions': {'D': .7}},
        {'cash': .5, 'positions': {'A': .2, 'C': .3}},
    ] if use_initial_states else [None] * len(signals))
    result = average_long_only_portfolios(
        frame, signals, settings, cost_multiplier=1.7,
        initial_states=states, return_terminal_states=True,
        return_individual_accounts=True,
    )
    individual = result.attrs['individual_accounts']
    for account, (signal, state) in enumerate(zip(signals, states)):
        scalar = long_only_portfolio(
            frame, signal, settings, cost_multiplier=1.7, initial_state=state)
        pd.testing.assert_frame_equal(
            individual.xs(account, level='account'), scalar[result.columns],
            atol=2e-15, rtol=1e-13,
        )
        expected_state = scalar.attrs['terminal_state']
        actual_state = result.attrs['terminal_states'][account]
        assert actual_state['cash'] == pytest.approx(expected_state['cash'], abs=2e-15)
        assert actual_state['positions'] == pytest.approx(expected_state['positions'], abs=2e-15)
    assert (individual.cost > 0).any()
    assert (individual.blocked_buy > 0).any()
    assert (individual.blocked_sell > 0).any()
    assert (individual.stale_weight > 0).any()


def test_individual_accounts_and_terminal_states_continue_across_quarters(account_case):
    frame, signals, settings = account_case
    whole = average_long_only_portfolios(
        frame, signals, settings, return_terminal_states=True,
        return_individual_accounts=True,
    )
    states = None
    aggregates = []
    individuals = []
    for _, part in frame.groupby(frame.date.dt.to_period('Q'), sort=True):
        selection = frame.index.get_indexer(part.index)
        detailed = average_long_only_portfolios(
            part, signals[:, selection], settings, initial_states=states,
            return_terminal_states=True, return_individual_accounts=True,
        )
        ordinary = average_long_only_portfolios(
            part, signals[:, selection], settings, initial_states=states,
            return_terminal_states=True,
        )
        assert ordinary.attrs['terminal_states'] == detailed.attrs['terminal_states']
        pd.testing.assert_frame_equal(detailed, ordinary, check_exact=True)
        states = detailed.attrs['terminal_states']
        individuals.append(detailed.attrs['individual_accounts'])
        detailed.attrs = {}
        aggregates.append(detailed)

    pd.testing.assert_frame_equal(pd.concat(aggregates), whole, check_exact=True)
    pd.testing.assert_frame_equal(
        pd.concat(individuals), whole.attrs['individual_accounts'], check_exact=True)
    assert states == whole.attrs['terminal_states']


def test_single_signal_vector_exports_account_zero(account_case):
    frame, signals, settings = account_case
    result = average_long_only_portfolios(
        frame, signals[0], settings, return_individual_accounts=True)
    individual = result.attrs['individual_accounts']
    np.testing.assert_array_equal(
        individual.index.get_level_values('account').unique(), [0])
    pd.testing.assert_frame_equal(
        individual.xs(0, level='account'), result, check_exact=True)
