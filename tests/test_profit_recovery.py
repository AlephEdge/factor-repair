import numpy as np
import pandas as pd
import pytest

from factor_repair.methods import profit_recovery as recovery

FACTORS = ['a', 'b']
DIRECTIONS = {'a': 1, 'b': -1}


def frame():
    dates = pd.date_range('2021-01-01', periods=36)
    rng = np.random.default_rng(13)
    data = pd.DataFrame([(date, asset) for date in dates for asset in ['A', 'B', 'C']],
                        columns=['date', 'asset'])
    data['a'] = rng.uniform(-1, 1, len(data))
    data['b'] = .7*data.a+rng.normal(0, .1, len(data))
    data['regime'] = rng.normal(0, .001, len(data))
    data['liquidity'] = rng.uniform(-1, 1, len(data))
    data['volatility'] = rng.uniform(-1, 1, len(data))
    data['eligible'] = True
    data['label_valid'] = True
    data['label_end'] = data.date+pd.Timedelta(days=2)
    data['target'] = rng.normal(0, .02, len(data))
    return data


def fit(data, **params):
    return recovery.fit(data, factors=FACTORS, directions=DIRECTIONS,
                        cutoff='2021-01-25', params=params)


def predict(model, data, history=None):
    return recovery.predict(model, data, factors=FACTORS, directions=DIRECTIONS,
                            history=history)


def test_fit_uses_only_strictly_settled_rows_and_no_target_values():
    data = frame()
    first = fit(data)
    changed = data.copy()
    changed.target = np.nan
    future = changed.label_end.ge('2021-01-25')
    changed.loc[future, FACTORS] = 100
    second = fit(changed)
    np.testing.assert_array_equal(first.coefficient, second.coefficient)
    np.testing.assert_array_equal(first.mean, second.mean)
    assert first.settings['latest_label_end'] == '2021-01-24'
    assert first.settings['training_end'] == '2021-01-22'


def test_clean_no_temporal_filter_is_oriented_identity():
    data = frame()
    model = fit(data, noise_sigma=0, persistence=0)
    got = predict(model, data)
    np.testing.assert_allclose(got.a, data.a, atol=1e-15)
    np.testing.assert_allclose(got.b, -data.b, atol=1e-15)


def test_joint_reconstruction_is_bounded_around_each_own_factor():
    data = frame()
    model = fit(data, noise_sigma=.8, persistence=0, max_displacement=.12)
    got = predict(model, data)
    original = data[FACTORS].mul(pd.Series(DIRECTIONS))
    assert np.max(np.abs(got[FACTORS].to_numpy()-original.to_numpy())) <= .1200000001
    assert not np.allclose(got.a, got.b)


def test_temporal_prediction_is_prefix_causal_and_key_order_invariant():
    data = frame()
    model = fit(data, persistence=.65)
    later = data.loc[data.date.ge('2021-01-25')]
    past = data.loc[data.date.lt('2021-01-25')]
    full = predict(model, later, history=past)
    prefix = later.loc[later.date.lt('2021-01-30')]
    short = predict(model, prefix, history=past)
    pd.testing.assert_frame_equal(full.loc[full.date.lt('2021-01-30')].reset_index(drop=True),
                                  short.reset_index(drop=True))
    shuffled = predict(model, later.sample(frac=1, random_state=8), history=past)
    pd.testing.assert_frame_equal(full.sort_values(['date', 'asset']).reset_index(drop=True),
                                  shuffled.sort_values(['date', 'asset']).reset_index(drop=True))


def test_history_future_overlap_ignored_and_save_load(tmp_path):
    data = frame()
    model = fit(data, persistence=.35)
    later = data.loc[data.date.ge('2021-01-25')]
    first = predict(model, later, history=data)
    past = data.loc[data.date.lt('2021-01-25')]
    second = predict(model, later, history=past)
    pd.testing.assert_frame_equal(first, second)
    recovery.save(model, tmp_path)
    loaded = recovery.load(tmp_path)
    pd.testing.assert_frame_equal(first, predict(loaded, later, history=past))


def test_missing_settlement_or_changed_factor_orientation_rejected():
    data = frame()
    with pytest.raises(ValueError, match='settled-label'):
        fit(data.drop(columns='label_end'))
    model = fit(data)
    with pytest.raises(ValueError, match='differ'):
        recovery.predict(model, data, factors=FACTORS, directions={'a': -1, 'b': -1})


@pytest.mark.parametrize('mode', ['scalar', 'auxiliary_gate', 'factor_bins'])
def test_economic_heads_use_settled_returns_and_remain_factor_anchored(mode, tmp_path):
    data = frame()
    model = fit(data, economic_mode=mode, persistence=0)
    changed = data.copy()
    changed.loc[changed.label_end.ge('2021-01-25'), 'target'] = 1e8
    unchanged = fit(changed, economic_mode=mode, persistence=0)
    np.testing.assert_array_equal(model.economic_coefficient, unchanged.economic_coefficient)
    changed.loc[changed.label_end.lt('2021-01-25'), 'target'] *= -1
    different = fit(changed, economic_mode=mode, persistence=0)
    assert not np.allclose(model.economic_coefficient, different.economic_coefficient)
    got = predict(model, data)
    original = data[FACTORS].mul(pd.Series(DIRECTIONS))
    assert np.max(np.abs(got[FACTORS].to_numpy()-original.to_numpy())) <= .3500000001
    recovery.save(model, tmp_path)
    pd.testing.assert_frame_equal(got, predict(recovery.load(tmp_path), data))
    # Gates have no independent return predictor path: zero measurement
    # disagreement must give the original measurement exactly.
    clean = fit(data, economic_mode=mode, noise_sigma=0, persistence=0)
    np.testing.assert_allclose(predict(clean, data)[FACTORS], original, atol=1e-14)
