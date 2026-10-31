"""Small checks of controlled recovery semantics, without financial outcomes."""
import json

import numpy as np
import pandas as pd
import pytest

from factor_repair.methods import measurement_recovery as method


class ObservationsOnly:
    def __init__(self, observations):
        self.observations = observations
        self.provenance = {'synthetic': True}

    @property
    def outcomes(self):
        raise AssertionError('Noise2Noise must not access outcomes')

    @property
    def execution(self):
        raise AssertionError('Noise2Noise must not access returns')


def _frame(year, count=96, seed=1):
    rng = np.random.default_rng(seed)
    latent = rng.uniform(-1, 1, (count, 2))
    frame = pd.DataFrame({
        'date': pd.Timestamp(f'{year}-02-01')+pd.to_timedelta(np.arange(count)//8, unit='D'),
        'asset': [f'S{i % 8}' for i in range(count)],
        'eligible': np.arange(count) % 9 != 0,
        'A': latent[:, 0], 'B': .8*latent[:, 0]+.2*latent[:, 1],
    })
    for name in method.PASSTHROUGH_FACTORS:
        frame[name] = rng.uniform(-1, 1, count)
    return frame


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    # Keep unit checks small. Production defaults remain 200k rows / 20 epochs.
    monkeypatch.setattr(method, 'MAX_EPOCHS', 4)
    monkeypatch.setattr(method, 'BATCH_SIZE', 32)
    monkeypatch.setattr(method, 'MAX_TRAIN_ROWS', 70)
    factors = ('A', 'B')+method.PASSTHROUGH_FACTORS
    directions = {name: -1 if i % 2 else 1 for i, name in enumerate(factors)}
    train = pd.concat([_frame(2019), _frame(2020, seed=2), _frame(2024, seed=3)])
    validation = pd.concat([_frame(2023, seed=4), _frame(2025, seed=5)])
    model = method.fit(ObservationsOnly(train), ObservationsOnly(validation),
                       factors=factors, directions=directions, output=tmp_path, seed=13)
    return model, factors, directions, tmp_path


def test_noise2noise_fits_observations_and_saves_auditable_protocol(fitted):
    model, factors, directions, output = fitted
    settings = json.loads((output/'settings.json').read_text())
    assert settings['uses_returns_or_outcomes'] is False
    assert settings['train_period']['start'].startswith('2019')
    assert settings['train_period']['end'].startswith('2020')
    assert settings['train_period']['eligible_rows_used'] == 70
    assert settings['validation_period']['start'].startswith('2023')
    assert settings['validation_period']['end'].startswith('2023')
    assert settings['architecture'] == [2, 64, 64, 2]
    assert settings['fixed_exclusion_rule'] == list(method.PASSTHROUGH_FACTORS)
    assert model.modeled_factors == ('A', 'B')
    assert model.passthrough_factors == method.PASSTHROUGH_FACTORS
    losses = pd.read_csv(output/'training_loss.csv')
    best = losses.loc[losses.validation_noisy_pair_mse.idxmin()]
    assert settings['best_epoch'] == int(best.epoch)
    assert settings['best_validation_noisy_pair_mse'] == pytest.approx(best.validation_noisy_pair_mse)
    assert (output/'model.pt').is_file()
    assert np.load(output/'linear_n2n.npz')['coefficient'].shape == (3, 2)
    assert len(pd.read_csv(output/'controlled_recovery_mse.csv')) == 2*2*3*3


def test_predict_uses_supplied_joint_vector_and_preserves_oriented_passthrough(fitted):
    model, factors, directions, _ = fitted
    frame = _frame(2024, seed=20)
    result = method.predict(model, frame, factors=factors, directions=directions)
    assert list(result) == ['date', 'asset']+list(factors)
    assert len(result) == len(frame)  # Includes observed ineligible rows.
    for name in method.PASSTHROUGH_FACTORS:
        np.testing.assert_array_equal(result[name], frame[name]*directions[name])
    # Permute a whole supplied vector within each date, without moving the keys.
    permuted = frame.copy()
    for _, group in frame.groupby('date', sort=False):
        permuted.loc[group.index, list(factors)] = group[list(factors)].iloc[::-1].to_numpy()
    shuffled = method.predict(model, permuted, factors=factors, directions=directions)
    for _, group in result.groupby('date', sort=False):
        np.testing.assert_allclose(shuffled.loc[group.index, list(factors)],
                                   group[list(factors)].iloc[::-1].to_numpy(), atol=1e-7)
    assert not np.allclose(result[['A', 'B']], shuffled[['A', 'B']])
    np.testing.assert_array_equal(result[['date', 'asset']], shuffled[['date', 'asset']])
    again = method.predict(model, frame, factors=factors, directions=directions)
    np.testing.assert_array_equal(result[list(factors)], again[list(factors)])


def test_sigma_zero_reports_actual_input_distortion_and_controlled_mse(fitted):
    model, factors, directions, _ = fitted
    frame = _frame(2024, seed=31)
    diagnostic = method.recovery_diagnostics(
        model, frame, factors=factors, directions=directions, split='heldout', seed=42)
    mean = diagnostic[diagnostic.factor == '__mean__'].set_index(['sigma', 'estimator'])
    assert mean.loc[(0., 'identity'), 'mse'] == 0.
    prediction = method.predict(model, frame, factors=factors, directions=directions)
    reference = frame.loc[frame.eligible, ['A', 'B']].mul(pd.Series(directions)).loc[:, ['A', 'B']]
    expected = ((prediction.loc[frame.eligible, ['A', 'B']].to_numpy()-reference.to_numpy())**2).mean()
    assert mean.loc[(0., 'mlp_n2n'), 'mse'] == pytest.approx(expected, abs=1e-8)
    assert .06 < mean.loc[(.3, 'identity'), 'mse'] < .12
    assert set(diagnostic.factor) == {'__mean__', 'A', 'B'}
    assert set(diagnostic.purpose) == {'sigma0_input_distortion', 'controlled_noise_recovery'}
    assert np.isfinite(diagnostic.mse).all()


def test_rejects_changed_orientation_and_missing_inputs(fitted):
    model, factors, directions, _ = fitted
    frame = _frame(2024)
    with pytest.raises(ValueError, match='directions'):
        method.predict(model, frame, factors=factors, directions=dict(directions, A=-1))
    with pytest.raises(ValueError, match='Missing observation'):
        method.predict(model, frame.drop(columns='A'), factors=factors, directions=directions)
