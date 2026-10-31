from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods.profit_exact_payoff import ExactPayoffModel, fit, predict, transform
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals
from factor_repair.execution import long_only_portfolio


def test_bounded_genuine_rank_change_and_identity():
    a = np.linspace(-1, 1, 1001)
    np.testing.assert_array_equal(transform(a, "identity"), a)
    for name in ("fold50", "fold75"):
        score = transform(a, name)
        assert np.max(np.abs(score-a)) <= 1
        assert np.any(np.diff(score) < 0)
        assert len(np.unique(score)) > 100
    assert transform([0.75], "fold75")[0] > transform([1.0], "fold75")[0]


def fixture():
    rows = []
    for t, date in enumerate(pd.date_range("2021-12-25", periods=6)):
        for i in range(5):
            rows.append(dict(date=date, asset=str(i), eligible=True, A=-1+i*.5,
                target=(i-2)*.005, label_end=date+pd.Timedelta(days=1), label_valid=True,
                can_buy=not (i==3 and t==1), can_sell=not (i==4 and t==2),
                mark_return=(i-2)*.005, benchmark_return=.001, stale_mark=False))
    frame = pd.DataFrame(rows)
    settings = ExecutionSettings(topk=2, n_drop=1)
    history = ResearchData("nasdaq100", frame[["date", "asset", "eligible", "A"]].copy(),
        frame[["date", "asset", "target", "label_end", "label_valid"]].copy(),
        frame[["date", "asset", "eligible", "can_buy", "can_sell", "mark_return", "benchmark_return", "stale_mark"]].copy(),
        {"A": "own"}, {}, {"execution_settings": settings})
    return history, settings


def test_exact_common_evaluation_parity_with_locks():
    history, settings = fixture()
    signals = history.observations[["date", "asset", "A"]].copy()
    # Change ranks to force actual turnover while buy/sell locks are active.
    signals.loc[signals.date.dt.day % 2 == 0, "A"] *= -1
    common = evaluate_signals(history.execution, {"x": signals}, settings,
        prediction_diagnostics=False).daily
    reference = long_only_portfolio(history.execution, signals.A.to_numpy(), settings)
    np.testing.assert_allclose(common.net_return, reference.net_return, atol=1e-14)
    np.testing.assert_allclose(common.cost, reference.cost, atol=1e-14)
    assert common.blocked_buy.sum()+common.blocked_sell.sum() > 0


def test_fit_causality_and_prediction_own_factor_only():
    history, _ = fixture()
    model = fit(history, cutoff="2022-01-01", factors=["A"], directions={"A": 1}, params={"family": "dual"})
    model = replace(model, choices={"A": "fold75"})
    original = predict(model, history.observations, factors=["A"], directions={"A": 1})
    poisoned = history.observations.assign(target=1e30, feature=1e30, label_valid=False)
    actual = predict(model, poisoned, factors=["A"], directions={"A": 1}, history=poisoned)
    pd.testing.assert_frame_equal(original, actual)
    history.outcomes.loc[0, "label_end"] = pd.Timestamp("2022-01-01")
    with pytest.raises(ValueError, match="unsettled"):
        fit(history, cutoff="2022-01-01", factors=["A"], directions={"A": 1}, params={})
