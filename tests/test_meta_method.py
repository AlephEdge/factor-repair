"""Small correctness checks for exact-gradient, causal Meta-SGD repair."""
import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods import learned_repair as meta


FACTORS = ['ROC5', 'MA5', 'KUP', 'VMA5']
DIRECTIONS = {'ROC5': 1, 'MA5': -1, 'KUP': 1, 'VMA5': -1}


def _data(start='2022-01-03', end='2023-06-30'):
    rng = np.random.default_rng(21)
    dates = pd.bdate_range(start, end)
    frame = pd.DataFrame([(d, f'S{a}') for d in dates for a in range(8)], columns=['date', 'asset'])
    frame['eligible'] = True
    frame['feature_date'] = frame.date-pd.offsets.BDay()
    for factor in FACTORS:
        frame[factor] = rng.uniform(-1, 1, len(frame))
    frame['liquidity'] = np.tile(np.linspace(-1, 1, 8), len(dates))
    frame['volatility'] = rng.uniform(-1, 1, len(frame))
    frame['regime'] = np.repeat(np.where(np.arange(len(dates)) % 2, -.01, .01), 8)
    outcomes = frame[['date', 'asset']].copy()
    outcomes['label_end'] = outcomes.date+pd.offsets.BDay()
    outcomes['label_valid'] = True
    outcomes['target'] = .02*(frame.ROC5*frame.liquidity)+rng.normal(0, .01, len(frame))
    return ResearchData('synthetic', frame, outcomes, pd.DataFrame(),
                        {f: f for f in FACTORS}, {f: f for f in ['regime', 'liquidity', 'volatility']}, {})


def _slice(data, start, end):
    observations = data.observations.loc[data.observations.date.between(start, end)].copy()
    outcomes = data.outcomes.loc[data.outcomes.date.between(start, end)].copy()
    return ResearchData(data.market, observations, outcomes, pd.DataFrame(), data.factors, data.features, {})


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    monkeypatch.setattr(meta, 'MAX_UPDATES', 4)
    monkeypatch.setattr(meta, 'VALIDATE_EVERY', 2)
    data = _data()
    model = meta.fit(_slice(data, '2022-01-01', '2022-12-31'),
                     _slice(data, '2023-01-01', '2023-04-30'),
                     factors=FACTORS, directions=DIRECTIONS, output=tmp_path)
    return data, model, tmp_path


def test_exact_meta_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    p, n = len(meta.BASIS), 3
    designs = rng.normal(size=(n, 30, p))
    support = np.matmul(designs.transpose(0, 2, 1), designs)/30
    designs = rng.normal(size=(n, 30, p))
    query = np.matmul(designs.transpose(0, 2, 1), designs)/30
    tasks = meta.Tasks(support, rng.normal(size=(n, p))*.1, query,
                       rng.normal(size=(n, p))*.1, np.ones(n), [{}]*n)
    parameters = rng.normal(size=2*p)*.2
    loss, dtheta, drate = meta._meta_loss_gradient(parameters[:p], parameters[p:], tasks)
    assert np.isfinite(loss)
    actual = np.concatenate([dtheta, drate])
    expected = np.empty_like(actual)
    for j in range(len(parameters)):
        high, low = parameters.copy(), parameters.copy()
        high[j] += 1e-6; low[j] -= 1e-6
        expected[j] = (meta._query_losses(high[:p], high[p:], tasks).mean()-
                       meta._query_losses(low[:p], low[p:], tasks).mean())/2e-6
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-6)


def test_daily_statistics_preserve_centering_and_squared_loss():
    data = _data('2022-01-03', '2022-01-03')
    data.observations.loc[0, 'eligible'] = False
    data.outcomes.loc[1, 'label_valid'] = False
    factors, signs = meta._selected(FACTORS, DIRECTIONS)
    statistics = meta._daily_statistics(data.observations, data.outcomes, factors, signs)
    design = meta._basis(data.observations, factors, signs)
    eligible = data.observations.eligible.to_numpy()
    np.testing.assert_allclose(design[:, eligible].mean(axis=1), 0, atol=1e-15)
    valid = eligible & data.outcomes.label_valid.to_numpy()
    n = int(valid.sum())
    y = 2*(data.outcomes.loc[valid, 'target'].rank().to_numpy()-1)/(n-1)-1
    y -= y.mean()
    theta = np.linspace(-.3, .2, len(meta.BASIS))
    expected = .5*np.mean((design[0, valid] @ theta-y)**2)
    actual = (.5*theta @ statistics.covariance[0, 0] @ theta-
              theta @ statistics.cross[0, 0]+.5*statistics.target_square[0])
    assert actual == pytest.approx(expected, abs=1e-14)


def test_family_holdout_and_saved_training_intervals(fitted):
    _, model, output = fitted
    tasks = pd.read_csv(output/'task_intervals.csv')
    assert not tasks.loc[tasks.factor.isin(['KUP', 'VMA5']), 'used_for_meta_update'].any()
    assert not tasks.loc[tasks.factor.isin(['KUP', 'VMA5']), 'used_for_early_stopping'].any()
    assert (pd.to_datetime(tasks.support_label_end_max) < pd.to_datetime(tasks.decision)).all()
    assert set(tasks.support_days) == {63}
    assert set(tasks.query_days) == {21}
    assert (model['alpha'] > 0).all()
    assert (model['alpha'] < meta.ALPHA_MAX).all()
    assert (output/'checkpoint.npz').exists()
    assert (output/'training_loss.csv').exists()


def test_monthly_adaptation_uses_actual_settlement_and_fixed_history(fitted):
    data, model, output = fitted
    # This is an old observation with an unusually late, not-yet-settled label.
    late = data.outcomes.date == pd.Timestamp('2023-04-28')
    data.outcomes.loc[late, 'label_end'] = pd.Timestamp('2023-07-03')
    test = _slice(data, '2023-05-01', '2023-05-31').observations
    real = meta.predict(model, test, factors=FACTORS, directions=DIRECTIONS, history=data)
    first_parameters = {k: v.copy() for k, v in model['monthly_parameters'].items()}
    permuted = test.copy()
    for _, indices in permuted.groupby('date').groups.items():
        permuted.loc[indices, FACTORS] = permuted.loc[indices, FACTORS].to_numpy()[::-1]
    shuffled = meta.predict(model, permuted, factors=FACTORS, directions=DIRECTIONS, history=data)
    assert list(real) == ['date', 'asset']+FACTORS
    assert np.isfinite(real[FACTORS].to_numpy()).all()
    assert not np.allclose(real[FACTORS], shuffled[FACTORS])
    assert len(model['monthly_parameters']) == len(first_parameters)
    for key, value in first_parameters.items():
        np.testing.assert_array_equal(model['monthly_parameters'][key], value)
    log = pd.read_csv(output/'adaptation_log.csv')
    assert len(log) == len(FACTORS)  # The shuffled call reuses the historical path.
    assert set(log.status) == {'adapted'}
    assert set(log.support_days) == {63}
    assert set(log.support_end) == {'2023-04-27'}
    assert (pd.to_datetime(log.support_label_end_max) < pd.to_datetime(log.decision)).all()


def test_current_and_future_targets_do_not_affect_month_parameters(fitted):
    data, model, _ = fitted
    test = _slice(data, '2023-05-01', '2023-05-31').observations
    original = meta.predict(model, test, factors=FACTORS, directions=DIRECTIONS, history=data)
    changed = _data()
    future = changed.outcomes.date >= pd.Timestamp('2023-05-01')
    changed.outcomes.loc[future, 'target'] = 1e8
    replayed = meta.predict(model, test, factors=FACTORS, directions=DIRECTIONS, history=changed)
    np.testing.assert_array_equal(original[FACTORS].to_numpy(), replayed[FACTORS].to_numpy())
