"""Behavioral checks for causal, identity-anchored peer measurement recovery."""
from copy import deepcopy
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_repair.methods import refined_measurement_recovery as method


FACTORS = ('noisy', 'noisy_alias', 'peer', 'constant')
DIRECTIONS = {'noisy': 1, 'noisy_alias': -1, 'peer': 1, 'constant': 1}


def _data(seed=11):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2019-01-02', '2022-12-01', freq='MS').append(
        pd.date_range('2023-01-02', periods=60, freq='B'))
    records = []
    for date in dates:
        signal = rng.normal(size=24)
        noisy = np.tanh(signal+rng.normal(0., .9, len(signal)))
        peer = np.tanh(signal+rng.normal(0., .12, len(signal)))
        for i in range(len(signal)):
            records.append(dict(date=date, asset=f'a{i:02}',
                feature_date=date-pd.Timedelta(days=1), eligible=True,
                noisy=noisy[i], noisy_alias=-noisy[i], peer=peer[i], constant=.2,
                latent=np.tanh(signal[i]), target=signal[i]+rng.normal(0., .05),
                label_end=date+pd.Timedelta(days=2), label_valid=True))
    frame = pd.DataFrame(records)
    observation_columns = ['date', 'asset', 'feature_date', 'eligible']+list(FACTORS)
    label_columns = ['date', 'asset', 'target', 'label_end', 'label_valid']
    train_mask = frame.date < '2023-01-01'
    train = SimpleNamespace(observations=frame.loc[train_mask, observation_columns].copy(),
        outcomes=frame.loc[train_mask, label_columns].copy(), provenance={})
    validation = SimpleNamespace(observations=frame.loc[~train_mask, observation_columns].copy(),
        outcomes=frame.loc[~train_mask, label_columns].copy(), provenance={})
    return train, validation, frame.loc[~train_mask, 'latent'].to_numpy()


@pytest.fixture
def fitted(tmp_path):
    train, validation, latent = _data()
    model = method.fit(train, validation, factors=FACTORS, directions=DIRECTIONS,
                       output=tmp_path/'fit', seed=17)
    return model, train, validation, latent


def test_target_blind_reconstruction_excludes_own_channel_and_alias(fitted):
    model, _, validation, _ = fitted
    values = method._values(validation.observations, FACTORS, DIRECTIONS)
    reference = method._peer_values(model.reconstructor, values)
    changed = values.copy()
    changed[:, 0] += 3.
    changed[:, 1] -= 7.
    after = method._peer_values(model.reconstructor, changed)
    np.testing.assert_allclose(after[:, 0], reference[:, 0], atol=0., rtol=0.)
    assert model.reconstructor.alias[0, 1]
    for degree in range(len(method.POLYNOMIAL_DEGREES)):
        assert model.reconstructor.coefficient[degree*len(FACTORS), 0] == 0.
        assert model.reconstructor.coefficient[degree*len(FACTORS)+1, 0] == 0.
    # Target's direct identity loading is exactly retained through the blend.
    original = method._repaired(model, values)
    only_target = values.copy()
    only_target[:, 0] += .1
    repaired = method._repaired(model, only_target)
    np.testing.assert_allclose(repaired[:, 0]-original[:, 0],
        .1*(1.-model.gamma*model.reliability[0]), atol=1e-14)
    assert 0 <= model.gamma*model.reliability[0] <= .5


def test_shape_orientation_serialization_permutation_and_current_row_only(fitted):
    model, _, validation, _ = fitted
    observations = validation.observations.sample(frac=1., random_state=5)
    observations['target'] = np.inf  # Never a prediction input.
    observations['label_valid'] = False
    observations['eligible'] = False  # Every valuation row is still returned.
    prediction = method.predict(model, observations, factors=FACTORS, directions=DIRECTIONS,
                                history=object())
    pd.testing.assert_frame_equal(prediction[['date', 'asset']], observations[['date', 'asset']])
    assert list(prediction) == ['date', 'asset']+list(FACTORS)
    assert np.isfinite(prediction[list(FACTORS)]).all().all()
    np.testing.assert_allclose(prediction.constant, observations.constant)
    restored = pickle.loads(pickle.dumps(model))
    again = method.predict(restored, observations, factors=FACTORS, directions=DIRECTIONS)
    pd.testing.assert_frame_equal(prediction, again)
    single = observations.iloc[[17]]
    one = method.predict(model, single, factors=FACTORS, directions=DIRECTIONS)
    pd.testing.assert_frame_equal(prediction.loc[single.index], one)
    identity = deepcopy(model)
    identity.gamma = 0.
    native = method.predict(identity, observations, factors=FACTORS, directions=DIRECTIONS)
    np.testing.assert_array_equal(native[list(FACTORS)],
        observations[list(FACTORS)].to_numpy()*[DIRECTIONS[f] for f in FACTORS])
    with pytest.raises(ValueError, match='Directions'):
        method.predict(model, observations, factors=FACTORS,
                       directions={**DIRECTIONS, 'peer': -1})


def test_settlement_future_outcomes_and_training_outcomes_do_not_leak(tmp_path):
    train, validation, _ = _data()
    class ObservationOnly:
        observations = train.observations
        provenance = {}
        @property
        def outcomes(self):
            raise AssertionError('Training outcomes may not be read')
    # The last validation decision is observed, but its label is unsettled.
    last_date = validation.observations.date.max()
    validation.outcomes.loc[validation.outcomes.date == last_date, 'label_end'] = pd.Timestamp('2024-01-01')
    future = validation.outcomes.iloc[:24].copy()
    future['date'] = pd.Timestamp('2024-07-01')
    future['label_end'] = pd.Timestamp('2024-07-03')
    future['target'] = np.inf
    validation.outcomes = pd.concat([validation.outcomes, future], ignore_index=True)
    first = method.fit(ObservationOnly(), validation, factors=FACTORS,
                       directions=DIRECTIONS, output=tmp_path/'one', seed=19)
    changed = deepcopy(validation)
    changed.outcomes.loc[changed.outcomes.date == last_date, 'target'] = -1e30
    changed.outcomes.loc[changed.outcomes.date >= '2024-01-01', 'target'] = -np.inf
    future_observations = changed.observations.iloc[:24].copy()
    future_observations['date'] = pd.Timestamp('2024-07-01')
    future_observations['feature_date'] = pd.Timestamp('2024-06-30')
    future_observations[list(FACTORS)] = np.inf
    changed.observations = pd.concat([changed.observations, future_observations],
                                     ignore_index=True)
    ObservationOnly.observations = pd.concat([train.observations, future_observations],
                                             ignore_index=True)
    second = method.fit(ObservationOnly(), changed, factors=FACTORS,
                        directions=DIRECTIONS, output=tmp_path/'two', seed=19)
    assert first.settings['validation_settled_rows'] == 59*24
    assert first.gamma == second.gamma
    np.testing.assert_array_equal(first.reliability, second.reliability)
    np.testing.assert_array_equal(first.reconstructor.coefficient,
                                  second.reconstructor.coefficient)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path/'one'/'validation_candidates.csv'),
                                  pd.read_csv(tmp_path/'two'/'validation_candidates.csv'))


def test_recovery_improves_a_known_noisy_measurement_and_keeps_constants(fitted):
    model, _, validation, latent = fitted
    assert model.gamma > 0.
    values = method._values(validation.observations, FACTORS, DIRECTIONS)
    repaired = method.predict(model, validation.observations,
                              factors=FACTORS, directions=DIRECTIONS)
    observed_mse = np.mean((values[:, 0]-latent)**2)
    repaired_mse = np.mean((repaired.noisy.to_numpy()-latent)**2)
    assert repaired_mse < .9*observed_mse
    assert model.reliability[3] == 0.
    diagnostics = method.recovery_diagnostics(model, validation.observations,
        factors=FACTORS, directions=DIRECTIONS, split='validation', seed=23)
    assert set(diagnostics.sigma) == {0., .3}
    assert len(diagnostics) == 2*2*(len(FACTORS)+1)
    clean = diagnostics[(diagnostics.estimator == 'identity') & (diagnostics.sigma == 0)]
    assert clean.mse.eq(0.).all()


def test_duplicate_keys_and_future_feature_timestamp_rejected(fitted):
    model, _, validation, _ = fitted
    observations = validation.observations
    with pytest.raises(ValueError, match='duplicate observation keys'):
        method.predict(model, pd.concat([observations, observations.iloc[[0]]]),
                       factors=FACTORS, directions=DIRECTIONS)
    future = observations.copy()
    future['feature_date'] = future.date
    with pytest.raises(ValueError, match='feature_date'):
        method.predict(model, future, factors=FACTORS, directions=DIRECTIONS)
