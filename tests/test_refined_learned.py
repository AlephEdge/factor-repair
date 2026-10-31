"""Scientific and interface checks for the independent learned refinement."""
from __future__ import annotations

import copy
from dataclasses import asdict
import pickle

import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods import refined_learned_repair as method
from factor_repair.signal_evaluation import ExecutionSettings


def _data(start='2022-01-03', periods=360, stocks=8):
    rng = np.random.default_rng(2901)
    dates = pd.bdate_range(start, periods=periods)
    n = periods*stocks
    observations = pd.DataFrame(dict(date=np.repeat(dates, stocks),
        asset=np.tile([f's{i}' for i in range(stocks)], periods), eligible=True,
        liquidity=rng.normal(size=n), volatility=rng.normal(size=n),
        regime=np.repeat(np.sin(np.arange(periods)/25)*.005, stocks),
        A=rng.normal(size=n), B=rng.normal(size=n)))
    outcomes = observations[['date', 'asset']].copy()
    outcomes['label_end'] = outcomes.date + pd.offsets.BDay(1)
    outcomes['label_valid'] = True
    outcomes['target'] = .01*observations.A + .002*rng.normal(size=n)
    execution = observations[['date', 'asset', 'eligible']].copy()
    execution['can_buy'] = True; execution['can_sell'] = True
    execution['mark_return'] = np.clip(outcomes.target, -.2, .2)
    execution['benchmark_return'] = 0.; execution['stale_mark'] = False
    return ResearchData('nasdaq100', observations, outcomes, execution,
        {'A': 'synthetic A', 'B': 'synthetic B'}, {},
        {'execution_settings': asdict(ExecutionSettings(topk=2, n_drop=1))})


def _model():
    mean, log_precision = method._initial()
    return method._new_model(mean, log_precision, 63, 21, ['A', 'B'], {'A': 1, 'B': -1})


def _synthetic_tasks():
    rng = np.random.default_rng(31)
    n, p = 14, len(method.BASIS)
    support_design = rng.normal(size=(n, 25, p))
    query_design = rng.normal(size=(n, 30, p))
    true_theta = rng.normal(size=(n, p))*.1
    true_theta[:, 0] += .3
    covariance = support_design.transpose(0, 2, 1) @ support_design / 25
    query_covariance = query_design.transpose(0, 2, 1) @ query_design / 30
    cross = np.einsum('bij,bj->bi', covariance, true_theta)
    query_cross = np.einsum('bij,bj->bi', query_covariance, true_theta)
    query_square = np.einsum('bi,bi->b', true_theta, query_cross)
    return method.Tasks(covariance, cross, query_covariance, query_cross,
                        query_square, [{} for _ in range(n)])


def test_exact_meta_gradient_matches_finite_difference():
    tasks = _synthetic_tasks()
    mean, log_precision = method._initial()
    mean += np.linspace(-.03, .04, len(mean))
    log_precision += np.linspace(-.2, .2, len(mean))
    parameters = np.r_[mean, log_precision]
    _, grad_mean, grad_precision = method._loss_gradient(mean, log_precision, tasks)
    numerical = np.zeros_like(parameters)
    p = len(mean)
    for j in range(len(parameters)):
        high, low = parameters.copy(), parameters.copy()
        high[j] += 1e-6; low[j] -= 1e-6
        numerical[j] = (method._loss_gradient(high[:p], high[p:], tasks)[0] -
                        method._loss_gradient(low[:p], low[p:], tasks)[0]) / 2e-6
    np.testing.assert_allclose(np.r_[grad_mean, grad_precision], numerical, atol=1e-8, rtol=1e-5)


def test_solver_is_exact_and_meta_learning_changes_adaptation(monkeypatch):
    tasks = _synthetic_tasks()
    initial_mean, initial_log = method._initial()
    theta = method._adapt(initial_mean, initial_log, tasks.covariance, tasks.cross)
    precision = np.exp(initial_log)
    residual = np.einsum('bij,bj->bi', tasks.covariance, theta) - tasks.cross + precision*(theta-initial_mean)
    np.testing.assert_allclose(residual, 0, atol=1e-12)
    before = method._loss_gradient(initial_mean, initial_log, tasks)[0]
    monkeypatch.setattr(method, 'OUTER_UPDATES', 180)
    mean, log_precision, curve = method._train(tasks, seed=7)
    after = method._loss_gradient(mean, log_precision, tasks)[0]
    assert after < before*.35
    assert np.linalg.norm(mean-initial_mean) > .05
    assert np.linalg.norm(log_precision-initial_log) > .1
    assert curve[-1]['train_query_objective'] < curve[0]['train_query_objective']
    # A support cross moment is a genuine adaptation input, not a logged stub.
    changed = method._adapt(mean, log_precision, tasks.covariance, -tasks.cross)
    assert np.max(np.abs(changed-theta)) > .05


def test_full_future_history_and_equal_time_labels_cannot_change_prediction():
    history = _data(periods=400)
    decision = pd.Timestamp('2023-03-01')
    observations = history.observations.loc[history.observations.date.between(decision, '2023-03-10')].copy()
    # A valid historical date whose labels settle exactly at the decision is excluded.
    equal_time = history.outcomes.date == pd.Timestamp('2023-02-28')
    history.outcomes.loc[equal_time, 'label_end'] = decision
    expected = method.predict(_model(), observations, factors=['A', 'B'],
                              directions={'A': 1, 'B': -1}, history=history)
    poisoned = copy.deepcopy(history)
    future = poisoned.outcomes.label_end >= decision
    poisoned.outcomes.loc[future, 'target'] = np.nan
    # Unsettled validity and future observation values are also irrelevant.
    poisoned.outcomes.loc[future, 'label_valid'] = False
    poisoned.observations.loc[poisoned.observations.date >= decision, ['A', 'B']] = np.nan
    actual = method.predict(_model(), observations, factors=['A', 'B'],
                            directions={'A': 1, 'B': -1}, history=poisoned)
    pd.testing.assert_frame_equal(expected, actual)
    # Reusing one model after a *settled* change must not return a stale cache.
    model = _model()
    before = method.predict(model, observations, factors=['A', 'B'], directions={'A': 1, 'B': -1}, history=history)
    settled = poisoned.outcomes.label_end < decision
    poisoned.outcomes.loc[settled, 'target'] *= -1
    after = method.predict(model, observations, factors=['A', 'B'], directions={'A': 1, 'B': -1}, history=poisoned)
    assert np.max(np.abs(after.A-before.A)) > .01
    assert all(record['strictly_settled'] for record in model['adaptation_records'])


def test_schema_row_order_ties_ineligible_and_pickle():
    history = _data(periods=20)
    observations = history.observations.sample(frac=1, random_state=4).copy()
    observations.index = np.arange(len(observations))*7+3
    observations.loc[observations.index[::5], 'eligible'] = False
    observations['B'] = 0.  # Constant factors remain finite; this prior uses only x.
    model = pickle.loads(pickle.dumps(_model()))
    result = method.predict(model, observations, factors=['B', 'A'], directions={'A': 1, 'B': -1})
    assert list(result) == ['date', 'asset', 'B', 'A']
    pd.testing.assert_frame_equal(result[['date', 'asset']], observations[['date', 'asset']].reset_index(drop=True))
    assert np.isfinite(result[['B', 'A']]).all().all()
    np.testing.assert_allclose(result.B, 0, atol=1e-15)
    empty = method.predict(model, observations.iloc[:0], factors=['A'], directions={'A': 1})
    assert list(empty) == ['date', 'asset', 'A'] and len(empty) == 0


def test_even_polynomial_context_edge_case_is_explicit():
    observations = _data(periods=1).observations
    observations['A'] = 0.
    model = _model()
    model['mean'][method.BASIS.index('p2_liquidity')] = .1
    result = method.predict(model, observations, factors=['A'], directions={'A': 1})
    # Frozen representation permits context variation for a constant factor.
    assert result.A.std() > .01


def test_multi_month_union_preserves_full_eligible_settlement():
    history = _data(periods=400)
    late_date = pd.Timestamp('2023-02-20')
    late = (history.outcomes.date == late_date) & (history.outcomes.asset == 's0')
    history.outcomes.loc[late, 'label_valid'] = False
    history.outcomes.loc[late, 'label_end'] = pd.Timestamp('2023-03-15')
    observations = history.observations.loc[
        history.observations.date.isin(pd.to_datetime(['2023-03-01', '2023-04-03']))].copy()
    before = method.predict(_model(), observations, factors=['A'], directions={'A': 1}, history=history)
    changed = copy.deepcopy(history)
    changed.outcomes.loc[changed.outcomes.date == late_date, 'target'] *= -100
    after = method.predict(_model(), observations, factors=['A'], directions={'A': 1}, history=changed)
    march = before.date == pd.Timestamp('2023-03-01')
    np.testing.assert_array_equal(before.loc[march, 'A'], after.loc[march, 'A'])
    statistics = method._daily_statistics(history, ['A'], np.array([1.]), cutoff='2023-04-01')
    position = statistics.dates.get_loc(late_date)
    assert statistics.label_ends[position] == pd.Timestamp('2023-03-15')


def test_each_signal_depends_on_its_factor_and_has_no_factor_identity_input():
    data = _data(periods=10)
    model = _model()
    original = method.predict(model, data.observations, factors=['A', 'B'], directions={'A': 1, 'B': -1})
    changed = data.observations.copy()
    changed['A'] *= -1
    perturbed = method.predict(model, changed, factors=['A', 'B'], directions={'A': 1, 'B': -1})
    np.testing.assert_allclose(original.B, perturbed.B)
    assert np.max(np.abs(original.A-perturbed.A)) > .05
    renamed = data.observations.rename(columns={'A': 'unseen'})
    relabeled = method.predict(model, renamed, factors=['unseen'], directions={'unseen': 1})
    np.testing.assert_allclose(original.A, relabeled.unseen)


def test_fit_writes_all_finite_candidates_and_rejects_future_development(tmp_path, monkeypatch):
    whole = _data(start='2022-01-03', periods=350)
    def subset(start, end):
        obs = whole.observations.loc[whole.observations.date.between(start, end)].copy()
        dates = obs.date.unique()
        return ResearchData(whole.market, obs,
            whole.outcomes.loc[whole.outcomes.date.isin(dates)].copy(),
            whole.execution.loc[whole.execution.date.isin(dates)].copy(),
            whole.factors, whole.features, whole.provenance)
    train, validation = subset('2022-01-01', '2022-12-31'), subset('2023-01-01', '2023-12-31')
    monkeypatch.setattr(method, 'CANDIDATES', ((20, 10), (40, 20)))
    monkeypatch.setattr(method, 'OUTER_UPDATES', 5)
    model = method.fit(train, validation, factors=['A', 'B'], directions={'A': 1, 'B': -1}, output=tmp_path)
    summary = pd.read_csv(tmp_path/'candidate_validation.csv')
    assert len(summary) == 2 and summary.selected.sum() == 1
    assert np.isfinite(summary.net_excess_total_return).all()
    assert model['protocol']['selected_candidate'] == int(summary.net_excess_total_return.argmax())
    assert (tmp_path/'selected_model.pkl').is_file()
    # The optimized development evaluator and public future-history path agree.
    statistics = method._daily_statistics(whole, ['A', 'B'], np.array([1., -1.]), cutoff='2024-01-01')
    expected, _ = method._predict_with_statistics(model,
        method._observations(validation, ['A', 'B']), ['A', 'B'], np.array([1., -1.]), statistics)
    actual = method.predict(model, validation.observations, factors=['A', 'B'],
                            directions={'A': 1, 'B': -1}, history=whole)
    pd.testing.assert_frame_equal(expected, actual)
    invalid = copy.deepcopy(validation)
    invalid.observations['date'] += pd.DateOffset(years=1)
    with pytest.raises(ValueError, match='2023'):
        method.fit(train, invalid, factors=['A', 'B'], directions={'A': 1, 'B': -1}, output=tmp_path/'invalid')


def test_observations_reject_outcomes_and_invalid_directions():
    observations = _data(periods=1).observations
    with pytest.raises(ValueError, match='Future outcomes'):
        method.predict(_model(), observations.assign(target=0), factors=['A'], directions={'A': 1})
    with pytest.raises(ValueError, match='direction'):
        method.predict(_model(), observations, factors=['A'], directions={'A': 0})
