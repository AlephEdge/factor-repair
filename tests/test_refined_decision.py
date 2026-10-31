"""Contract, causal state, and actual trading mechanism of the frozen filter."""
import pickle
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods import refined_decision_focused as method
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals


def observations(days=70, assets=("A", "B"), start="2021-01-04"):
    dates = pd.bdate_range(start, periods=days)
    index = pd.MultiIndex.from_product([dates, assets], names=["date", "asset"])
    result = index.to_frame(index=False)
    rng = np.random.default_rng(71)
    result["eligible"] = True
    result["F"] = rng.uniform(-1, 1, len(result))
    result["G"] = rng.uniform(-1, 1, len(result))
    return result


def model(weight=0.5, half_life=3, factors=("F", "G")):
    return dict(weight=weight, half_life=half_life, factors=list(factors),
                directions={f: 1 for f in factors}, selected=1)


def research(obs):
    execution = obs[["date", "asset", "eligible"]].copy()
    for column in ("can_buy", "can_sell"):
        execution[column] = True
    execution["stale_mark"] = False
    execution["mark_return"] = 0.001
    execution["benchmark_return"] = 0.0
    outcomes = obs[["date", "asset"]].copy()
    outcomes["label_end"] = outcomes.date + pd.Timedelta(days=1)
    outcomes["target"] = 0.001
    outcomes["label_valid"] = True
    settings = ExecutionSettings(topk=1, n_drop=1)
    return ResearchData("synthetic", obs, outcomes, execution, {"F": "own factor", "G": "own factor"}, {},
                        dict(actual_start=str(obs.date.min().date()),
                             actual_end=str(obs.date.max().date()), execution_settings=asdict(settings)))


def keyed(result):
    return result.set_index(["date", "asset"]).sort_index()


def test_same_rows_orientation_identity_and_pickling():
    obs = observations().sample(frac=1, random_state=2)
    before = obs.copy(deep=True)
    fitted = model(weight=0)
    fitted["directions"]["G"] = -1
    result = method.predict(pickle.loads(pickle.dumps(fitted)), obs,
                            factors=["F", "G"], directions={"F": 1, "G": -1})
    assert list(result.columns) == ["date", "asset", "F", "G"]
    pd.testing.assert_frame_equal(result[["date", "asset"]], obs[["date", "asset"]].reset_index(drop=True))
    np.testing.assert_array_equal(result.F, obs.F)
    np.testing.assert_array_equal(result.G, -obs.G)
    pd.testing.assert_frame_equal(obs, before)


def test_finite_kernel_matches_reference_and_resets_on_ineligibility():
    obs = observations(60, assets=("A",))
    obs.loc[obs.index == 15, "eligible"] = False
    result = method.predict(model(), obs, factors=["F", "G"], directions={"F": 1, "G": 1})
    reference, past = [], []
    for row in obs.itertuples():
        if not row.eligible:
            reference.append(0.0)
            past = []
            continue
        if past:
            old = np.asarray(past[-12:][::-1])
            weights = 2 ** (-np.arange(len(old)) / 3)
            memory = np.average(old, weights=weights)
            reference.append(row.F + 0.5 * np.clip(memory - row.F, -0.5, 0.5))
        else:
            reference.append(row.F)
        past.append(row.F)
    np.testing.assert_allclose(result.F, reference, atol=5e-8)
    assert result.F.iloc[16] == pytest.approx(obs.F.iloc[16])


def test_future_rows_and_row_order_cannot_change_prior_predictions():
    obs = observations(80)
    prefix = obs[obs.date < sorted(obs.date.unique())[45]]
    expected = method.predict(model(), prefix, factors=["F", "G"], directions={"F": 1, "G": 1})
    future = obs.copy()
    future.loc[~future.index.isin(prefix.index), ["F", "G"]] = 10000
    batch = method.predict(model(), future, factors=["F", "G"], directions={"F": 1, "G": 1})
    np.testing.assert_array_equal(keyed(expected), keyed(batch).loc[keyed(expected).index])
    shuffled = method.predict(model(), obs.sample(frac=1, random_state=3),
                                factors=["F", "G"], directions={"F": 1, "G": 1})
    ordered = method.predict(model(), obs, factors=["F", "G"], directions={"F": 1, "G": 1})
    pd.testing.assert_frame_equal(keyed(shuffled), keyed(ordered))


def test_history_is_strictly_prior_and_accepts_researchdata():
    obs = observations(80)
    split = sorted(obs.date.unique())[50]
    current = obs[obs.date >= split]
    past = obs[obs.date < split]
    expected = method.predict(model(), current, factors=["F", "G"], directions={"F": 1, "G": 1}, history=past)
    poisoned = research(obs.copy())
    poisoned.observations.loc[poisoned.observations.date >= split, ["F", "G"]] = np.nan
    poisoned.outcomes["target"] = np.nan
    actual = method.predict(model(), current, factors=["F", "G"], directions={"F": 1, "G": 1}, history=poisoned)
    pd.testing.assert_frame_equal(actual, expected)
    whole = method.predict(model(), obs, factors=["F", "G"], directions={"F": 1, "G": 1})
    pd.testing.assert_frame_equal(keyed(actual), keyed(whole).loc[keyed(actual).index])


def test_factor_identity_bounded_adjustment_and_current_dependence():
    obs = observations()
    before = method.predict(model(), obs, factors=["F", "G"], directions={"F": 1, "G": 1})
    changed = obs.copy()
    changed["G"] = -10 * changed.G
    after = method.predict(model(), changed, factors=["F", "G"], directions={"F": 1, "G": 1})
    np.testing.assert_array_equal(before.F, after.F)
    assert (np.abs(before.F - obs.F) <= 0.25000005).all()
    assert (np.abs(before.G - obs.G) <= 0.25000005).all()
    deleted = obs.copy()
    deleted["F"] = 0.0
    gone = method.predict(model(), deleted, factors=["F", "G"], directions={"F": 1, "G": 1})
    np.testing.assert_array_equal(gone.F, 0.0)
    # Hold real historical state fixed while perturbing today's current factor.
    last = obs[obs.date == obs.date.max()]
    past = obs[obs.date < obs.date.max()]
    low = method.predict(model(), last, factors=["F", "G"], directions={"F": 1, "G": 1}, history=past)
    higher = last.copy()
    higher["F"] += 0.02
    high = method.predict(model(), higher, factors=["F", "G"], directions={"F": 1, "G": 1}, history=past)
    assert ((high.F - low.F) >= 0.01 - 1e-7).all()


def test_actual_execution_filter_reduces_noise_trades_and_paid_cost():
    obs = observations(80)
    day_number = obs.groupby("date", sort=True).ngroup()
    obs["F"] = np.where(obs.asset == "A", np.where(day_number % 5 == 4, -0.01, 0.10), 0.0)
    data = research(obs)
    data.execution["mark_return"] = np.where(data.execution.asset == "A", 0.001, 0.0)
    native = method._filtered(obs, ["F"], {"F": 1}, 0.0, 1)
    repaired = method._filtered(obs, ["F"], {"F": 1}, 0.5, 3)
    settings = ExecutionSettings(topk=1, n_drop=1)
    evaluation = evaluate_signals(data.execution, {"native": native, "repaired": repaired}, settings)
    native_daily = evaluation.daily[evaluation.daily.method == "native"]
    repaired_daily = evaluation.daily[evaluation.daily.method == "repaired"]
    assert repaired_daily.cost.sum() < native_daily.cost.sum() / 3
    assert repaired_daily.turnover.sum() < native_daily.turnover.sum() / 3
    assert np.log1p(repaired_daily.net_return).sum() > np.log1p(native_daily.net_return).sum()


def test_settlement_is_strict_and_future_targets_are_unused():
    data = research(observations(6))
    cutoff = sorted(data.observations.date.unique())[4]
    data.outcomes["target"] = np.nan
    data.outcomes["label_valid"] = False
    frame = method._settled_execution(data, cutoff)
    ends = data.outcomes[data.outcomes.date.isin(frame.date)]
    assert (ends.label_end < cutoff).all()
    assert cutoff not in frame.date.unique()
    # Equality at the cutoff is also excluded.
    same_day = data.outcomes.loc[data.outcomes.label_end == cutoff, "date"]
    assert not frame.date.isin(same_day).any()


def test_finite_search_uses_only_one_validation_candidate_and_failure_falls_back(tmp_path):
    train = research(observations(140))
    validation = research(observations(100, start="2022-01-03"))
    calls = []

    def executed(frame, signals, settings):
        i = len(calls)
        calls.append(i)
        dates = pd.DatetimeIndex(sorted(frame.date.unique()), name="date")
        # Train gains rise by candidate; validation's single winner loses.
        gain = 0 if i in (0, 7) else i * 0.00001 if i < 7 else -0.0001
        daily = pd.DataFrame(dict(net_return=0.001 + gain, cost=0.0002 if i in (0, 7) else 0.0001,
                                  turnover=0.1), index=dates)
        return daily, {"annual_return": float(gain)}

    with patch.object(method, "_execute", side_effect=executed):
        fitted = method.fit(train, validation, factors=["F", "G"], directions={"F": 1, "G": 1},
                            output=tmp_path, seed=7)
    assert len(calls) == 9
    assert fitted["train_winner"] == 6
    assert fitted["selected"] == 0
    assert fitted["weight"] == 0.0
    assert fitted["warm_history"].date.nunique() == method.MAX_HISTORY
    assert (tmp_path / "protocol.json").exists()
    assert (tmp_path / "search.csv").exists()
    pickle.loads(pickle.dumps(fitted))


def test_reject_changed_factor_direction_contract():
    with pytest.raises(ValueError, match="match the fitted contract"):
        method.predict(model(), observations(), factors=["F", "G"], directions={"F": -1, "G": 1})
