"""Mechanism, original-factor dependence, and timing tests for direction B."""
import pickle

import numpy as np
import pandas as pd

from factor_repair.data_provider import ResearchData
from factor_repair.methods.exploratory_b import ProjectionModel, fit, predict


def _observations():
    random = np.random.default_rng(13)
    n = 30
    x = random.normal(size=(n, 2))
    x -= x.mean(axis=0)
    residual = random.normal(size=n)
    design = np.column_stack([np.ones(n), x])
    residual -= design @ np.linalg.lstsq(design, residual, rcond=None)[0]
    frame = pd.DataFrame({'date': pd.Timestamp('2023-01-03'),
        'asset': [f's{i:02}' for i in range(n)], 'eligible': True,
        'volatility': x[:, 0], 'liquidity': x[:, 1],
        'A': residual+2*x[:, 0]-.5*x[:, 1]})
    return frame, residual


def _model(strength=.75):
    return ProjectionModel(strength, ('A',), {'A': 1}, (), 7)


def _predict(frame, model=None, **kwargs):
    return predict(_model() if model is None else model, frame,
        factors=['A'], directions={'A': 1}, **kwargs)


def test_projection_attenuates_profiles_but_preserves_factor_residual():
    observations, residual = _observations()
    a = observations.A.to_numpy()
    b = _predict(observations).A.to_numpy()
    x = observations[['volatility', 'liquidity']].to_numpy()
    project_a = x @ np.linalg.lstsq(x, a-a.mean(), rcond=None)[0]
    project_b = x @ np.linalg.lstsq(x, b-b.mean(), rcond=None)[0]
    np.testing.assert_allclose(project_b, .25*project_a, atol=1e-12)
    np.testing.assert_allclose(b-project_b, residual, atol=1e-12)
    assert np.linalg.norm(b) >= .25*np.linalg.norm(a)
    assert not np.array_equal(np.argsort(a), np.argsort(b))


def test_original_factor_is_necessary_and_scaling_is_preserved():
    observations, _ = _observations()
    baseline = _predict(observations)
    zero = observations.assign(A=0.)
    np.testing.assert_allclose(_predict(zero).A, 0.)
    doubled = observations.assign(A=2*observations.A)
    np.testing.assert_allclose(_predict(doubled).A, 2*baseline.A, atol=1e-12)
    np.testing.assert_allclose(_predict(observations, _model(0.)).A, observations.A)


def test_no_outcome_history_or_future_cross_section_leakage():
    observations, _ = _observations()
    baseline = _predict(observations)
    future = observations.assign(date=pd.Timestamp('2025-01-01'), A=1e9,
        volatility=-1e15, liquidity=1e15)

    class ForbiddenHistory:
        def __getattr__(self, name):
            raise AssertionError(f'History must never be read: {name}')

    contaminated = pd.concat([observations, future], ignore_index=True).assign(
        target=1e50, label_valid=False, label_end=pd.Timestamp('2099-01-01'),
        mark_return=1e20, can_buy=False, can_sell=False)
    result = _predict(contaminated, history=ForbiddenHistory()).iloc[:len(observations)]
    pd.testing.assert_frame_equal(result.reset_index(drop=True), baseline)


def test_rows_and_eligibility_control_only_the_current_projection():
    observations, _ = _observations()
    observations.loc[0, 'eligible'] = False
    baseline = _predict(observations)
    poisoned = observations.copy()
    poisoned.loc[0, ['A', 'volatility', 'liquidity']] = [999., 1e30, -1e30]
    changed = _predict(poisoned)
    np.testing.assert_allclose(changed.A.iloc[1:], baseline.A.iloc[1:])
    assert changed.A.iloc[0] == 999.
    shuffled = observations.sample(frac=1, random_state=4)
    shuffled_result = _predict(shuffled).sort_values('asset').reset_index(drop=True)
    pd.testing.assert_frame_equal(shuffled_result, baseline, atol=1e-12, rtol=1e-12)


def test_collinear_constant_profiles_and_pickling_are_safe():
    observations, _ = _observations()
    observations['liquidity'] = observations.volatility
    assert np.isfinite(_predict(observations).A).all()
    observations[['volatility', 'liquidity']] = 0.
    np.testing.assert_allclose(_predict(observations).A, observations.A)
    restored = pickle.loads(pickle.dumps(_model()))
    pd.testing.assert_frame_equal(_predict(observations, restored), _predict(observations))


def _training_data(target_is_residual=True, unsettled_target=100.):
    frame, residual = _observations()
    chunks = []
    labels = []
    for year in [2019, 2020, 2021, 2022]:
        for month in [3, 9]:
            decision = pd.Timestamp(year, month, 2)
            chunks.append(frame.assign(date=decision, feature_date=decision-pd.Timedelta(days=1)))
            labels.append(frame[['date', 'asset']].assign(date=decision,
                target=residual if target_is_residual else frame.A.to_numpy(),
                label_end=decision+pd.Timedelta(days=1), label_valid=True))
    # This decision occurs during train but its outcome is not settled at fit.
    decision = pd.Timestamp('2022-12-30')
    chunks.append(frame.assign(date=decision, feature_date=decision-pd.Timedelta(days=1)))
    labels.append(frame[['date', 'asset']].assign(date=decision, target=unsettled_target,
        label_end=pd.Timestamp('2023-01-03'), label_valid=True))
    observations = pd.concat(chunks, ignore_index=True)
    outcomes = pd.concat(labels, ignore_index=True)
    return ResearchData('synthetic', observations, outcomes, pd.DataFrame(),
        {'A': 'original'}, {'volatility': 'lagged', 'liquidity': 'lagged'}, {})


def test_fit_uses_training_labels_but_never_validation_or_unsettled_labels(tmp_path):
    class ForbiddenValidation:
        def __getattr__(self, name):
            raise AssertionError(f'Validation must not select the model: {name}')

    fitted = fit(_training_data(), ForbiddenValidation(), factors=['A'],
        directions={'A': 1}, output=tmp_path/'first', seed=7)
    assert fitted.strength == .75
    poisoned = fit(_training_data(unsettled_target=-1e30), ForbiddenValidation(), factors=['A'],
        directions={'A': 1}, output=tmp_path/'second', seed=7)
    assert fitted == poisoned
    unneeded = fit(_training_data(target_is_residual=False), ForbiddenValidation(), factors=['A'],
        directions={'A': 1}, output=tmp_path/'third', seed=7)
    assert unneeded.strength == 0.
