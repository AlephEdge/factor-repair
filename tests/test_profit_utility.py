"""Gradient, settlement and identity checks for economic-utility learning."""
import copy
import pickle

import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods import profit_utility as method
from factor_repair.methods import refined_learned_repair as original


def data(periods=40):
    rng = np.random.default_rng(19)
    dates = pd.bdate_range('2021-01-04', periods=periods)
    n, stocks = len(dates)*8, 8
    obs = pd.DataFrame(dict(date=np.repeat(dates, stocks), asset=np.tile([f's{i}' for i in range(stocks)], periods),
        eligible=True, A=rng.normal(size=n), B=rng.normal(size=n), liquidity=rng.normal(size=n),
        volatility=rng.normal(size=n), regime=np.repeat(np.sin(np.arange(periods))*.005, stocks)))
    outcomes = obs[['date', 'asset']].copy()
    outcomes['target'] = .005*obs.A+.002*rng.normal(size=n)
    outcomes['label_end'] = outcomes.date+pd.offsets.BDay(1)
    outcomes['label_valid'] = True
    return ResearchData('nasdaq100', obs, outcomes, pd.DataFrame(), {'A': '', 'B': ''}, {}, {})


def test_exact_nine_coordinate_basis_and_identity():
    history = data(1)
    day = history.observations
    signs = np.array([1., -1.])
    np.testing.assert_array_equal(method._basis(day, ['A', 'B'], signs), original._basis(day, ['A', 'B'], signs))
    identity = np.einsum('fnp,fp->nf', method._basis(day, ['A', 'B'], signs), method._anchor(2))
    np.testing.assert_allclose(identity, method._rank(day[['A', 'B']].to_numpy()*signs, np.ones(len(day), bool)), atol=1e-14)


def test_profit_and_turnover_gradient_matches_finite_difference():
    history = data(7)
    panel = method._training_panel(history, '2022-01-01', ['A', 'B'], np.array([1., -1.]), 6)
    theta = method._anchor(2).ravel()+np.linspace(-.04, .05, 18)
    options = dict(temperature=.25, anchor_penalty=.002, buy_cost_bps=5., sell_cost_bps=15.)
    _, gradient = method._loss_gradient(theta, panel, **options)
    numerical = []
    for j in range(len(theta)):
        high, low = theta.copy(), theta.copy()
        high[j] += 1e-6
        low[j] -= 1e-6
        numerical.append((method._loss_gradient(high, panel, **options)[0]-
                          method._loss_gradient(low, panel, **options)[0])/2e-6)
    np.testing.assert_allclose(gradient, numerical, atol=2e-10, rtol=2e-5)


def test_fit_ignores_unsettled_values_and_equal_time_labels():
    history = data()
    cutoff = pd.Timestamp('2021-02-15')
    history.outcomes.loc[history.outcomes.date == '2021-02-12', 'label_end'] = cutoff
    params = dict(lookback_days=20, max_iter=12)
    before = method.fit(history, cutoff=cutoff, factors=['A', 'B'], directions={'A': 1, 'B': -1}, params=params)
    poisoned = copy.deepcopy(history)
    unknown = poisoned.outcomes.label_end >= cutoff
    poisoned.outcomes.loc[unknown, 'target'] = np.nan
    poisoned.outcomes.loc[unknown, 'label_valid'] = False
    unknown_days = poisoned.outcomes.loc[unknown, 'date'].unique()
    poisoned.observations.loc[poisoned.observations.date.isin(unknown_days), ['A', 'B']] = np.nan
    after = method.fit(poisoned, cutoff=cutoff, factors=['A', 'B'], directions={'A': 1, 'B': -1}, params=params)
    np.testing.assert_array_equal(before['coefficients'], after['coefficients'])
    assert pd.Timestamp(before['protocol']['label_end_max']) < cutoff
    assert before['protocol']['fitted_loss'] < before['protocol']['initial_loss']


def test_factor_isolation_row_order_pickle_and_no_prediction_history_access():
    history = data()
    model = method.fit(history, cutoff='2022-01-01', factors=['A', 'B'], directions={'A': 1, 'B': -1},
                       params=dict(lookback_days=20, max_iter=6))
    query = history.observations.sample(frac=1, random_state=4)
    model = pickle.loads(pickle.dumps(model))
    before = method.predict(model, query, factors=['B', 'A'], directions={'A': 1, 'B': -1}, history=object())
    changed = query.copy()
    changed['A'] *= -1
    after = method.predict(model, changed, factors=['B', 'A'], directions={'A': 1, 'B': -1})
    pd.testing.assert_frame_equal(before[['date', 'asset']], query[['date', 'asset']].reset_index(drop=True))
    np.testing.assert_array_equal(before.B, after.B)
    assert np.max(np.abs(before.A-after.A)) > .01
    assert model['coefficients'].shape == (2, 9)
    assert (model['coefficients'][:, 0] >= .1).all()
    assert len(method.predict(model, query.iloc[:0], factors=['A'], directions={'A': 1})) == 0
    with pytest.raises(ValueError, match='Future outcomes'):
        method.predict(model, query.assign(target=0.), factors=['A'], directions={'A': 1})
