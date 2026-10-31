import pickle

import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods.exploratory_c import (
    Calibration, PayoffCalibrationModel, _basis, _fit_shapes, predict,
)


def model(calibration=None):
    return PayoffCalibrationModel(
        {"A": calibration or Calibration((0.0, 0.0, -1.0), 0.804, 0.25)},
        {"A": 1}, {}, "2023-01-01", {}, 7)


def observations(values):
    return pd.DataFrame({"date": pd.Timestamp("2023-01-03"),
        "asset": [f"stock_{i}" for i in range(len(values))],
        "eligible": True, "A": values})


def test_bounded_reordering_preserves_broad_original_order_and_zero():
    data = observations([-1.0, -0.5, 0.0, 0.5, 0.95, 1.0])
    scores = predict(model(), data, factors=["A"], directions={"A": 1}).A
    assert np.max(np.abs(scores-data.A)) <= 0.25
    assert scores.iloc[2] == 0
    assert scores.iloc[0] < scores.iloc[3]
    assert scores.iloc[4] > scores.iloc[5]  # A monotone rescaling cannot do this.
    for i, a in enumerate(data.A):
        for j, b in enumerate(data.A):
            if a-b > 0.5:
                assert scores.iloc[i] > scores.iloc[j]


def test_identity_and_factor_dependence():
    data = observations([-0.7, 0.0, 0.7])
    identity = model(Calibration((100.0, -200.0, 100.0), 1.0, 0.0))
    np.testing.assert_array_equal(predict(identity, data, factors=["A"],
        directions={"A": 1}).A, data.A)
    constant = observations([0.0, 0.0, 0.0])
    output = predict(model(), constant, factors=["A"], directions={"A": 1})
    assert output.A.nunique() == 1
    changed = predict(model(), data, factors=["A"], directions={"A": 1})
    assert changed.A.nunique() > 1
    with pytest.raises(ValueError):
        predict(model(), data.drop(columns="A"), factors=["A"], directions={"A": 1})


def test_prediction_ignores_outcomes_auxiliaries_future_history_and_row_order():
    data = observations(np.linspace(-1, 1, 21))
    expected = predict(model(), data, factors=["A"], directions={"A": 1})
    poisoned = data.assign(target=1e30, label_end=pd.Timestamp("2099-01-01"),
        label_valid=False, volatility=-1e30, liquidity=1e30)
    history = poisoned.assign(date=pd.Timestamp("2099-01-01"))
    actual = predict(model(), poisoned, factors=["A"], directions={"A": 1},
                     history=history)
    pd.testing.assert_frame_equal(actual, expected)
    permuted = predict(model(), poisoned.sample(frac=1, random_state=1),
        factors=["A"], directions={"A": 1}, history=history)
    pd.testing.assert_frame_equal(permuted.sort_values("asset").reset_index(drop=True),
        expected.sort_values("asset").reset_index(drop=True))
    restored = pickle.loads(pickle.dumps(model()))
    pd.testing.assert_frame_equal(predict(restored, data, factors=["A"],
        directions={"A": 1}), expected)


def training_data():
    rows = []
    for day in pd.date_range("2019-01-02", periods=6):
        for i, a in enumerate(np.linspace(-1, 1, 9)):
            rows.append(dict(date=day, asset=f"stock_{i}", eligible=True,
                A=a, target=float(-a*a), label_valid=True,
                label_end=day+pd.Timedelta(days=1)))
    frame = pd.DataFrame(rows)
    # This decision precedes cutoff, but its outcome has not settled.
    frame.loc[0, "label_end"] = pd.Timestamp("2020-01-01")
    return ResearchData("nasdaq100", frame[["date", "asset", "eligible", "A"]],
        frame[["date", "asset", "target", "label_end", "label_valid"]],
        pd.DataFrame(), {"A": "original"}, {}, {})


def test_strict_settlement_purge_and_nonlinear_response_learning():
    data = training_data()
    expected = _fit_shapes(data, "2020-01-01", ["A"], {"A": 1})["A"]
    data.outcomes.loc[0, "target"] = 1e30
    actual = _fit_shapes(data, "2020-01-01", ["A"], {"A": 1})["A"]
    assert actual == expected
    # On this synthetic U-shaped payoff, the fitted even component is negative.
    assert expected.coefficients[0] < 0
    assert len(expected.coefficients) == 3


def test_ineligible_rows_and_directions_do_not_use_future_validity():
    data = observations([-0.5, 0.5, 1.0]).assign(label_valid=[False, True, False])
    output = predict(model(), data, factors=["A"], directions={"A": 1})
    assert len(output) == len(data)
    assert np.isfinite(output.A).all()
    data.loc[1, "eligible"] = False
    assert predict(model(), data, factors=["A"], directions={"A": 1}).A.iloc[1] == 0
    with pytest.raises(ValueError, match="directions"):
        predict(model(), data, factors=["A"], directions={"A": -1})


def test_fit_uses_supplied_execution_settings_instead_of_repository_defaults(tmp_path,monkeypatch):
    from factor_repair.methods import exploratory_c as method
    train=training_data()
    validation=training_data()
    train.execution=train.observations[['date','asset']].copy()
    validation.observations['date']=pd.Timestamp('2023-01-03')
    train.provenance['execution_settings']=dict(topk=3,n_drop=0,buy_cost_bps=17,sell_cost_bps=23)
    captured=[]
    def evaluate(execution,signals,settings,**kwargs):
        captured.append(settings)
        raise RuntimeError('captured settings')
    monkeypatch.setattr(method,'evaluate_signals',evaluate)
    with pytest.raises(RuntimeError,match='captured settings'):
        method.fit(train,validation,factors=['A'],directions={'A':1},output=tmp_path,seed=7)
    assert captured[0].topk==3 and captured[0].n_drop==0
    assert captured[0].buy_cost_bps==17 and captured[0].sell_cost_bps==23
