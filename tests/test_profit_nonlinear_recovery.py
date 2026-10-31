import dataclasses
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import numpy as np
import pandas as pd
import pytest
from factor_repair.data_provider import ResearchData
from factor_repair.methods import profit_nonlinear_recovery as method
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals


def sample():
    rng = np.random.default_rng(81)
    dates = pd.bdate_range('2021-01-01', periods=16)
    obs = pd.DataFrame({'date': np.repeat(dates, 8), 'asset': list('abcdefgh')*16,
        'eligible': True, 'A': rng.uniform(-1, 1, 128), 'B': rng.uniform(-1, 1, 128),
        'context': rng.uniform(-1, 1, 128)})
    outcomes = obs[['date', 'asset']].assign(target=.02*obs.context,
        label_end=obs.date+pd.offsets.BDay(), label_valid=True)
    execution = obs[['date', 'asset', 'eligible']].assign(can_buy=True, can_sell=True,
        mark_return=.01*obs.context, benchmark_return=0., stale_mark=False)
    return ResearchData('synthetic', obs, outcomes, execution, {'A':'A', 'B':'B'},
        {'context':'context'}, {'execution_settings': dataclasses.asdict(ExecutionSettings(2, 1))})


def fitted(data):
    return method.fit(data, cutoff='2021-01-20', factors=['A','B'],
        directions={'A':1,'B':-1}, params={'epochs':2, 'width':8, 'alpha':.7}, seed=9)


def test_causal_settlement_and_nonidentical_anchored_heads():
    data = sample()
    m1 = fitted(data)
    altered = sample()
    late = (altered.outcomes.date >= pd.Timestamp('2021-01-20')) | (altered.outcomes.label_end >= pd.Timestamp('2021-01-20'))
    altered.outcomes.loc[late, 'target'] = 9999
    m2 = fitted(altered)
    args = dict(factors=['A','B'], directions={'A':1,'B':-1})
    p1 = method.predict(m1, data.observations, **args)
    p2 = method.predict(m2, data.observations, **args)
    np.testing.assert_array_equal(p1[['A','B']], p2[['A','B']])
    a = data.original_signals(['A','B'], args['directions'])
    correction = p1[['A','B']].to_numpy()-a[['A','B']].to_numpy()
    assert np.max(np.abs(correction)) <= .7
    assert m1.settings['original_A_coefficient'] == 1
    assert not np.allclose(p1.A, p1.B)
    zero = data.observations.copy()
    zero['A'] = 0.
    assert np.all(method.predict(m1, zero, **args).A == 0.)
    m1.settings['alpha'] = 0.
    np.testing.assert_array_equal(method.predict(m1, data.observations, **args)[['A','B']], a[['A','B']])


def test_joint_observation_permutation_and_signal_alignment():
    data = sample()
    model = fitted(data)
    args = dict(factors=['A','B'], directions={'A':1,'B':-1})
    before = method.predict(model, data.observations, **args)
    permuted = data.observations.copy()
    for _, group in permuted.groupby('date'):
        permuted.loc[group.index, ['A','B','context']] = group[['A','B','context']].iloc[::-1].to_numpy()
    after = method.predict(model, permuted, **args)
    for _, group in before.groupby('date'):
        np.testing.assert_allclose(after.loc[group.index, ['A','B']], group[['A','B']].iloc[::-1], atol=1e-7)
    assert before[['date','asset']].equals(data.observations[['date','asset']])
    settings = ExecutionSettings(2,1)
    first = evaluate_signals(data.execution, {'m':before}, settings, prediction_diagnostics=False)
    second = evaluate_signals(data.execution, {'m':before.sample(frac=1, random_state=2)}, settings, prediction_diagnostics=False)
    np.testing.assert_array_equal(first.daily.net_return, second.daily.net_return)
    with pytest.raises(ValueError, match='directions'):
        method.predict(model, data.observations, factors=['A','B'], directions={'A':-1,'B':-1})
