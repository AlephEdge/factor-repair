"""Availability, factor preservation, and finite conditional-rule semantics."""
from dataclasses import asdict
import pickle

import numpy as np
import pandas as pd
import pytest

from factor_repair.data_provider import ResearchData
from factor_repair.methods import refined_condition as condition
from factor_repair.signal_evaluation import ExecutionSettings


def _data(dates, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for date in pd.to_datetime(dates):
        state = rng.permutation(np.linspace(-1, 1, 24))
        factor = rng.uniform(-1, 1, 24)
        for i in range(24):
            rows.append(dict(date=date, asset=f"s{i:02d}", feature_date=date-pd.Timedelta(days=1),
                eligible=True, f=factor[i], g=-factor[i], state=state[i], constant=0.01))
    observations = pd.DataFrame(rows)
    outcomes = observations[["date", "asset"]].copy()
    outcomes["target"] = observations.f * (1 + 0.5 * observations.state) * 0.01
    outcomes["label_end"] = observations.date + pd.Timedelta(days=1)
    outcomes["label_valid"] = True
    execution = observations[["date", "asset", "eligible"]].copy()
    execution["can_buy"] = True
    execution["can_sell"] = True
    execution["stale_mark"] = False
    execution["mark_return"] = outcomes.target
    execution["benchmark_return"] = 0.0
    return ResearchData("synthetic", observations, outcomes, execution,
        {"f": "original", "g": "negative original"}, {"state": "observed state", "constant": "date-constant"},
        {"execution_settings": asdict(ExecutionSettings(topk=5, n_drop=1))})


@pytest.fixture(scope="module")
def fitted():
    train = _data(list(pd.bdate_range("2019-01-02", periods=80)) +
                  list(pd.bdate_range("2022-01-03", periods=80)))
    validation = _data(pd.bdate_range("2023-01-03", periods=25), seed=8)
    model = condition.fit(train, validation, factors=["f", "g"], directions={"f": 1, "g": -1}, seed=11)
    return train, validation, model


def test_rule_is_positive_bounded_original_factor_scaling():
    data = _data(["2023-02-01"])
    rule = condition.ConditionRule("f", "state", 1, 0.01, 0.001, 2, 2)
    repaired = condition._apply(data.observations, ["f", "g"], {"f": 1, "g": -1}, [rule], 0.5)
    rank = condition._state_ranks(data.observations, "state")
    np.testing.assert_allclose(repaired.f, data.observations.f * (1 + 0.5 * rank))
    np.testing.assert_allclose(repaired.g, -data.observations.g)
    multiplier = repaired.f.to_numpy() / data.observations.f.to_numpy()
    assert multiplier.min() == pytest.approx(0.5)
    assert multiplier.max() == pytest.approx(1.5)
    assert (np.sign(repaired.f) == np.sign(data.observations.f)).all()


def test_no_evidence_is_exact_identity_and_full_row_set():
    train = _data(pd.bdate_range("2022-01-03", periods=10))
    validation = _data(pd.bdate_range("2023-01-03", periods=10))
    model = condition.fit(train, validation, factors=["f", "g"], directions={"f": 1, "g": -1})
    assert model.rules == ()
    assert model.strength == 0
    obs = _data(["2024-01-03"]).observations.sample(frac=1, random_state=1)
    actual = condition.predict(model, obs, factors=["f", "g"], directions={"f": 1, "g": -1})
    assert actual.columns.tolist() == ["date", "asset", "f", "g"]
    pd.testing.assert_frame_equal(actual[["date", "asset"]], obs[["date", "asset"]])
    np.testing.assert_array_equal(actual.f, obs.f)
    np.testing.assert_array_equal(actual.g, -obs.g)


def test_rule_learning_chooses_state_and_excludes_date_constant(fitted):
    _, _, model = fitted
    assert model.diagnostics["usable_features"] == ["state"]
    assert model.rules
    assert all(rule.feature == "state" and rule.side == 1 for rule in model.rules)
    assert model.diagnostics["candidate_count"] == 4


def test_prediction_is_frozen_and_history_cannot_supply_labels(fitted):
    _, _, model = fitted
    obs = _data(["2024-01-03"]).observations
    history = pd.DataFrame({"date": ["2099-01-01"], "target": [1e9], "label_end": ["2099-01-02"]})
    args = dict(factors=["f", "g"], directions={"f": 1, "g": -1})
    first = condition.predict(model, obs, **args)
    second = condition.predict(pickle.loads(pickle.dumps(model)), obs, history=history, **args)
    pd.testing.assert_frame_equal(first, second)
    # Selecting on validation labels must not retroactively change validation.
    early = obs.copy()
    early["date"] = pd.Timestamp("2023-01-03")
    early["feature_date"] = early.date-pd.Timedelta(days=1)
    earlier = condition.predict(model, early, **args)
    np.testing.assert_array_equal(earlier.f, early.f)


def test_unsettled_training_labels_cannot_affect_rule_learning(fitted):
    train, validation, _ = fitted
    cutoff = validation.observations.date.min()
    train.outcomes.loc[:23, "label_end"] = cutoff + pd.Timedelta(days=30)
    before = condition._learn_rules(train, ["f", "g"], {"f": 1, "g": -1}, cutoff)
    train.outcomes.loc[:23, "target"] = 1e12
    after = condition._learn_rules(train, ["f", "g"], {"f": 1, "g": -1}, cutoff)
    assert before == after


def test_unsettled_validation_labels_cannot_affect_selection(fitted):
    train, validation, _ = fitted
    unavailable = validation.outcomes.date == validation.outcomes.date.max()
    validation.outcomes.loc[unavailable, "label_end"] = pd.Timestamp("2024-01-03")
    args = dict(factors=["f", "g"], directions={"f": 1, "g": -1})
    first = condition.fit(train, validation, **args)
    validation.outcomes.loc[unavailable, "target"] = -1e12
    validation.execution.loc[unavailable.to_numpy(), "mark_return"] = 1e5
    second = condition.fit(train, validation, **args)
    assert first.rules == second.rules
    assert first.strength == second.strength
    assert first.diagnostics["validation_selection"] == second.diagnostics["validation_selection"]


def test_full_observed_state_ranks_do_not_depend_on_label_validity():
    data = _data(["2022-01-03"])
    before = condition._state_ranks(data.observations, "state")
    data.outcomes["label_valid"] = data.observations.f > 0
    after = condition._state_ranks(data.observations, "state")
    np.testing.assert_array_equal(before, after)
    data.observations["state"] = 1.0
    np.testing.assert_array_equal(condition._state_ranks(data.observations, "state"), 0)


def test_feature_dates_must_precede_decisions(fitted):
    _, _, model = fitted
    data = _data(["2024-01-03"])
    data.observations["feature_date"] = data.observations.date
    with pytest.raises(ValueError, match="strictly before"):
        condition.predict(model, data.observations, factors=["f"], directions={"f": 1})
