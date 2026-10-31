"""The bounded family, strict fitting prefix and net-profit selection contract."""
from dataclasses import asdict

import numpy as np
import pandas as pd

from factor_repair.data_provider import ResearchData
from factor_repair.methods import decision_focused as original
from factor_repair.methods import profit_decision as method
from factor_repair.signal_evaluation import ExecutionSettings


def research():
    dates = pd.bdate_range("2021-10-01", "2022-04-08")
    obs = pd.MultiIndex.from_product([dates, ["A", "B", "C", "D"]],
        names=["date", "asset"]).to_frame(index=False)
    obs["eligible"] = True
    # Native F picks A; a negative liquidity coefficient can pick profitable B.
    obs["F"] = np.tile([0.12, 0.10, -0.1, -0.2], len(dates))
    obs["G"] = -obs.F
    obs["liquidity"] = np.tile([1.0, -1.0, 0.5, -0.5], len(dates))
    obs["volatility"] = 0.0
    obs["regime"] = np.repeat(np.sin(np.arange(len(dates))) * .001, 4)
    execution = obs[["date", "asset", "eligible"]].copy()
    execution["can_buy"] = True
    execution["can_sell"] = True
    execution["stale_mark"] = False
    execution["mark_return"] = np.where(execution.asset == "B", .004, -.001)
    execution["benchmark_return"] = 0.0
    outcomes = obs[["date", "asset"]].copy()
    outcomes["label_end"] = outcomes.date + pd.offsets.BDay(1)
    outcomes["target"] = 0.0
    outcomes["label_valid"] = True
    settings = ExecutionSettings(topk=1, n_drop=1)
    return ResearchData("test", obs, outcomes, execution, {"F": "F", "G": "G"}, {},
        dict(actual_start=str(dates.min().date()), actual_end=str(dates.max().date()),
             execution_settings=asdict(settings)))


def test_same_six_term_family_and_amplitude_for_every_candidate():
    data = research()
    factors, directions = ["F", "G"], {"F": 1, "G": -1}
    assert len(method.settings_grid()) == 12
    for params in method.settings_grid():
        for theta in method.coefficient_candidates(params):
            assert theta.shape == (6,)
            assert np.count_nonzero(theta) <= 6
            expected = original._score(data.observations, factors, directions, theta, .001)
            actual = method._score(data.observations, factors, directions, theta, .001)
            pd.testing.assert_frame_equal(actual, expected)
            z = data.observations[factors].to_numpy() * [1, -1]
            assert np.max(np.abs(actual[factors].to_numpy() - z)) <= .2500001


def test_identity_preserves_keys_and_explicit_orientation():
    data = research()
    obs = data.observations.sample(frac=1, random_state=1)
    actual = method._score(obs, ["F", "G"], {"F": 1, "G": -1}, np.zeros(6), .001)
    pd.testing.assert_frame_equal(actual[["date", "asset"]], obs[["date", "asset"]].reset_index(drop=True))
    np.testing.assert_array_equal(actual.F, obs.F.astype("float32"))
    np.testing.assert_array_equal(actual.G, -obs.G.astype("float32"))


def test_fit_excludes_unsettled_dates_and_future_execution_and_ignores_targets(tmp_path):
    data = research()
    cutoff = pd.Timestamp("2022-04-01")
    past = method.settled_history(data, cutoff)
    assert (past.outcomes.label_end < cutoff).all()
    assert not (past.outcomes.label_end == cutoff).any()
    params = dict(search="singleton", lookback_quarters=2, cache=str(tmp_path / "cache"))
    expected = method.fit(data, cutoff=cutoff, factors=["F"], directions={"F": 1}, params=params)
    data.execution.loc[data.execution.date >= "2022-03-31", "mark_return"] = 100.0
    data.observations.loc[data.observations.date >= "2022-03-31", "F"] = 100.0
    data.outcomes["target"] = np.nan
    data.outcomes["label_valid"] = False
    actual = method.fit(data, cutoff=cutoff, factors=["F"], directions={"F": 1}, params=params)
    assert actual == expected
    assert list((tmp_path / "cache").glob("*.csv.gz"))


def test_fit_selects_paid_trading_profit_and_prunes_terms(tmp_path):
    data = research()
    params = dict(search="singleton", lookback_quarters=2)
    model = method.fit(data, cutoff="2022-04-01", factors=["F"], directions={"F": 1},
        params=params, output=tmp_path)
    assert model["theta"][0] == -1.0
    assert model["active_coefficients"] == 1
    log = pd.read_csv(tmp_path / "search.csv")
    assert log.loc[model["selected"], "fit_log_return"] > log.loc[0, "fit_log_return"]
    assert "log_return_2021Q4" in log and "log_return_2022Q1" in log
    omitted = method.coefficient_candidates(dict(search="sobol", omit=[0, 4]))
    assert (omitted[:, [0, 4]] == 0).all()


def test_regime_singleton_is_rank_preserving_with_fixed_amplitude():
    data = research()
    obs = data.observations.copy()
    obs["F"] = np.tile([-1., -.01, .01, 1.], obs.date.nunique())
    for sign in (-1., 1.):
        theta = np.zeros(6)
        theta[4] = sign
        actual = method._score(obs, ["F"], {"F": 1}, theta, .00001)
        for _, group in actual.groupby("date"):
            assert np.all(np.diff(group.F.to_numpy()) > 0)


def test_original_control_reproduces_source_fit_on_same_settled_prefix(tmp_path):
    data = research()
    past = method.settled_history(data, "2022-04-01")
    train = method._subset(past, past.observations.date < pd.Timestamp("2022-01-01"))
    validation = method._subset(past, past.observations.date >= pd.Timestamp("2022-01-01"))
    expected = original.fit(train, validation, factors=["F"], directions={"F": 1},
        output=tmp_path / "source")
    actual = method.fit(data, cutoff="2022-04-01", factors=["F"], directions={"F": 1},
        params=dict(search="original", lookback_quarters=0), output=tmp_path / "control")
    np.testing.assert_array_equal(actual["theta"], expected["theta"])
    assert actual["scale"] == expected["scale"]
    assert actual["selected"] == expected["selected"]
