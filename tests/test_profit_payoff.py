import pickle

import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods import profit_payoff as method


def data():
    records = []
    for date in pd.date_range("2022-01-03", periods=10):
        for i, a in enumerate(np.linspace(-1., 1., 31)):
            records.append(dict(date=date, asset=f"s{i:02d}", A=a,
                eligible=True, label_valid=True, label_end=date+pd.Timedelta(days=1),
                target=-0.03*a*a+0.002*a))
    frame = pd.DataFrame(records)
    frame.loc[0, "label_end"] = pd.Timestamp("2023-01-01")
    return ResearchData("synthetic", frame[["date", "asset", "eligible", "A"]],
        frame[["date", "asset", "target", "label_valid", "label_end"]],
        pd.DataFrame(), {"A": "original"}, {},
        {"execution_settings": {"topk": 6, "n_drop": 1, "buy_cost_bps": 5., "sell_cost_bps": 15.}})


def test_settlement_and_recent_window():
    source = data()
    settings = method.Settings(amplitude=1.)
    expected = method.fit(source, cutoff="2023-01-01", factors=["A"],
                          directions={"A": 1}, params=settings)
    source.outcomes.loc[0, "target"] = 1e30
    actual = method.fit(source, cutoff="2023-01-01", factors=["A"],
                        directions={"A": 1}, params=settings)
    assert actual.corrections == expected.corrections
    # The univariate learner detects the concave monetary payoff.
    values = np.asarray(expected.corrections["A"])
    assert values[0] < values[len(values)//2]
    assert values[-1] < values[len(values)//2]


def test_bounded_unit_original_correction_and_identity():
    source = data()
    model = method.fit(source, cutoff="2023-01-01", factors=["A"],
                       directions={"A": 1}, params=method.Settings(amplitude=0.5))
    observation = source.observations
    output = method.predict(model, observation, factors=["A"], directions={"A": 1})
    assert np.max(np.abs(output.A-observation.A)) <= 0.50000001
    assert np.all(output.loc[observation.A == 0, "A"] == 0.)
    model.settings = method.IDENTITY
    np.testing.assert_array_equal(method.predict(model, observation, factors=["A"],
        directions={"A": 1}).A, observation.A)


def test_predict_is_rowwise_and_ignores_future_information():
    source = data()
    model = method.fit(source, cutoff="2023-01-01", factors=["A"],
                       directions={"A": 1}, params=method.Settings())
    observation = source.observations.iloc[:31].copy()
    expected = method.predict(model, observation, factors=["A"], directions={"A": 1})
    poisoned = observation.assign(target=1e30, label_end=pd.Timestamp("2099-01-01"),
                                  label_valid=False, unrelated_predictor=-1e30)
    actual = method.predict(pickle.loads(pickle.dumps(model)), poisoned,
        factors=["A"], directions={"A": 1}, history=poisoned)
    pd.testing.assert_frame_equal(actual, expected)
    shuffled = method.predict(model, poisoned.sample(frac=1, random_state=7),
                              factors=["A"], directions={"A": 1})
    pd.testing.assert_frame_equal(shuffled.sort_values("asset").reset_index(drop=True),
                                  expected.sort_values("asset").reset_index(drop=True))


def test_forward_fit_respects_cutoff_and_provenance():
    source = data()
    source.observations.date += pd.DateOffset(years=3)
    source.outcomes.date += pd.DateOffset(years=3)
    source.outcomes.label_end += pd.DateOffset(years=3)
    fitted = method.fit(source, cutoff="2026-01-01", factors=["A"],
                        directions={"A": 1}, params=method.Settings())
    assert fitted.execution_settings["topk"] == 6
    assert fitted.selection["unit_original_coefficient"] == 1.
    assert fitted.selection["max_bounded_correction"] <= 1.
    with pytest.raises(ValueError, match="precede cutoff"):
        method.fit(source, cutoff="2025-01-05", factors=["A"],
                   directions={"A": 1}, params=method.Settings())
    with pytest.raises(ValueError, match="development-only"):
        method.rolling_signals(source, factors=["A"], directions={"A": 1},
                               settings=method.Settings(), end="2024-03-31")


def test_ineligible_and_direction_contract():
    source = data()
    fitted = method.fit(source, cutoff="2023-01-01", factors=["A"],
                        directions={"A": 1}, params=method.Settings())
    observation = source.observations.iloc[:31].copy()
    observation.loc[0, "eligible"] = False
    observation.loc[0, "A"] = np.nan
    output = method.predict(fitted, observation, factors=["A"], directions={"A": 1})
    assert output.A.iloc[0] == 0.
    with pytest.raises(ValueError, match="directions"):
        method.predict(fitted, observation, factors=["A"], directions={"A": -1})


def test_frozen_per_factor_setting_and_serialization():
    source = data()
    params = {"per_factor": {"A": {"target": "return", "months": 12,
              "amplitude": 0.5, "smoothness": 0.02}}}
    fitted = method.fit(source, cutoff="2023-01-01", factors=["A"],
                        directions={"A": 1}, params=params)
    assert fitted.selection["parameters"] == params
    restored = pickle.loads(pickle.dumps(fitted))
    expected = method.predict(fitted, source.observations, factors=["A"], directions={"A": 1})
    actual = method.predict(restored, source.observations, factors=["A"], directions={"A": 1})
    pd.testing.assert_frame_equal(actual, expected)
    assert np.max(np.abs(actual.A-source.observations.A)) <= 0.50000001
