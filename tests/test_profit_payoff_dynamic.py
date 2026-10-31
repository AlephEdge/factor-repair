from dataclasses import asdict
import pickle

import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods import profit_payoff_dynamic as method
from factor_repair.signal_evaluation import ExecutionSettings


def data():
    records = []
    dates = pd.date_range("2019-01-01", "2021-12-31", freq="BME")
    for number, date in enumerate(dates):
        for i, rank in enumerate(np.linspace(-1., 1., 17)):
            a = float(np.clip(rank + 0.05*np.sin(number+i), -1., 1.))
            records.append(dict(date=date, asset=f"s{i:02d}", A=a, eligible=True,
                label_end=date+pd.Timedelta(days=1), label_valid=True,
                target=-0.03*a*a+0.002*a, mark_return=0.002-0.003*a*a,
                benchmark_return=0., can_buy=True, can_sell=True, stale_mark=False))
    frame = pd.DataFrame(records)
    return ResearchData("synthetic", frame[["date", "asset", "eligible", "A"]],
        frame[["date", "asset", "target", "label_end", "label_valid"]],
        frame[["date", "asset", "eligible", "can_buy", "can_sell", "mark_return", "benchmark_return", "stale_mark"]],
        {"A": "own factor"}, {}, {"execution_settings": asdict(ExecutionSettings(topk=4, n_drop=1))})


def test_genuine_prior_origins_strict_settlement_and_bounds(monkeypatch):
    history = data()
    calls = []
    original = method.source.fit_shape

    def checked(data, cutoff, **kwargs):
        table = data.supervised(cutoff)
        assert (table.label_end < pd.Timestamp(cutoff)).all()
        calls.append(pd.Timestamp(cutoff))
        return original(data, cutoff, **kwargs)

    monkeypatch.setattr(method.source, "fit_shape", checked)
    model = method.fit(history, cutoff="2022-01-01", factors=["A"], directions={"A": 1},
                       params={"lookback_quarters": 4, "uncertainty_penalty": 0.})
    assert set(pd.date_range("2021-01-01", "2021-10-01", freq="QS")) <= set(calls)
    for inner in model.selection["inner_origins"]:
        assert pd.Timestamp(inner["latest_training_label_end"]) < pd.Timestamp(inner["origin"])
        assert pd.Timestamp(inner["origin"]) <= pd.Timestamp(inner["validation_start"])
        assert pd.Timestamp(inner["validation_end"]) < pd.Timestamp("2022-01-01")
    observations = history.observations.iloc[-17:]
    prediction = method.predict(model, observations, factors=["A"], directions={"A": 1})
    assert np.max(np.abs(prediction.A-observations.A.to_numpy())) <= 1.00000001
    poisoned = observations.assign(target=1e30, unrelated_predictor=1e30)
    pd.testing.assert_frame_equal(prediction, method.predict(pickle.loads(pickle.dumps(model)),
        poisoned, factors=["A"], directions={"A": 1}, history=poisoned))


def test_unsettled_tail_does_not_enter_selection_or_refit():
    history = data()
    last = history.outcomes.date == history.outcomes.date.max()
    history.outcomes.loc[last, "label_end"] = pd.Timestamp("2022-01-01")
    params = {"lookback_quarters": 2, "uncertainty_penalty": 0.}
    expected = method.fit(history, cutoff="2022-01-01", factors=["A"], directions={"A": 1}, params=params)
    history.outcomes.loc[last, "target"] = 1e30
    history.execution.loc[last.to_numpy(), "mark_return"] = 1e30
    actual = method.fit(history, cutoff="2022-01-01", factors=["A"], directions={"A": 1}, params=params)
    assert expected.selection == actual.selection
    assert expected.corrections == actual.corrections


def test_selection_uses_only_recent_candidate_accounts():
    rows = []
    dates = pd.date_range("2021-01-31", "2021-12-31", freq="ME")
    candidate = method.source.CANDIDATES[0]
    for date in dates:
        for family in method.FAMILIES:
            value = 0. if family == method.source.IDENTITY else -0.01
            if family == candidate:
                value = -0.1 if date.month <= 6 else 0.02
            rows.append(dict(date=date, method=family.key, signal="A", net_return=value))
    sleeves = pd.DataFrame(rows)
    recent, _ = method.select_settings(sleeves, "2022-01-01", factors=["A"], settings=method.Settings(2, 0.))
    long, _ = method.select_settings(sleeves, "2022-01-01", factors=["A"], settings=method.Settings(4, 0.))
    assert recent["A"] == candidate
    assert long["A"] == method.source.IDENTITY
    with pytest.raises(ValueError, match="three frozen"):
        method.Settings(8, 0.)


def test_fit_cutoff_contract():
    history = data()
    with pytest.raises(ValueError, match="strictly precede"):
        method.fit(history, cutoff="2021-10-01", factors=["A"], directions={"A": 1}, params={})
    with pytest.raises(ValueError, match="quarterly origin"):
        method.fit(history, cutoff="2022-01-02", factors=["A"], directions={"A": 1}, params={})
