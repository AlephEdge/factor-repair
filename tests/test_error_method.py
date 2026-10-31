import json

import joblib
import numpy as np
import pandas as pd

from factor_repair.data_provider import ResearchData
from factor_repair.methods import error_correction as method


def _data(start, periods=35, n_assets=20, constant=False):
    dates = pd.bdate_range(start, periods=periods)
    frame = pd.DataFrame([(date, f"S{i:02d}") for date in dates
                          for i in range(n_assets)], columns=["date", "asset"])
    rng = np.random.default_rng(5)
    frame["A"] = rng.uniform(-1, 1, len(frame))
    frame["C"] = 0.25
    frame["liquidity"] = rng.uniform(-1, 1, len(frame))
    frame["volatility"] = rng.uniform(-1, 1, len(frame))
    frame["regime"] = np.repeat(np.linspace(-0.01, 0.01, periods), n_assets)
    frame["feature_date"] = frame.date - pd.offsets.BDay(1)
    frame["eligible"] = True
    observations = frame.copy()
    target = frame.A.to_numpy() if constant else (
        frame.A.to_numpy() * np.where(frame.liquidity > 0, 1, -1))
    outcomes = frame[["date", "asset"]].assign(
        target=target, label_end=frame.date + pd.offsets.BDay(1), label_valid=True)
    return ResearchData("toy", observations, outcomes, pd.DataFrame(),
                        {"A": "a", "C": "constant"}, {}, {})


def test_pair_error_is_exact_reencoding_and_respects_frozen_direction():
    table = pd.DataFrame({
        "A": [-1.0, 0.0, 1.0], "target": [0.1, 0.3, 0.2],
        "liquidity": [0.1, 0.2, 0.3], "volatility": [0.4, 0.5, 0.6],
        "regime": [0.01, 0.01, 0.01]})
    pairs = np.array([0, 1, 0]), np.array([1, 2, 2])
    x, error, stats = method._training_pairs(table, "A", 1, pairs)
    np.testing.assert_array_equal(error, [0, 1, 0])
    np.testing.assert_allclose(x[:, :2], [[1, -0.5], [1, 0.5], [2, 0]])
    np.testing.assert_allclose(x[:, 2:4], [[0.2, 0.1], [0.3, 0.2], [0.3, 0.1]])
    _, reversed_error, _ = method._training_pairs(table, "A", -1, pairs)
    np.testing.assert_array_equal(reversed_error, 1 - error)
    assert stats["used_pairs"] == 3


def test_fit_purges_unsettled_labels_and_records_constant_fallbacks(tmp_path):
    train, validation = _data("2019-01-02", constant=True), _data("2023-01-03")
    train.observations.loc[0, "eligible"] = False
    train.outcomes.loc[1, "label_valid"] = False
    model = method.fit(train, validation, factors=["A", "C"],
                       directions={"A": 1, "C": -1}, output=tmp_path)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    expected_rows = len(train.observations) - 20 - 2
    assert metadata["train"]["supervised_rows"] == expected_rows
    assert metadata["train"]["label_end_interval"]["end"] <= str(
        train.observations.date.max().date())
    assert metadata["factor_status"]["A"]["status"] == "constant_single_class"
    assert metadata["factor_status"]["C"]["status"] == "constant_no_pairs"
    assert len((tmp_path / "training_log.jsonl").read_text().splitlines()) == 2
    reloaded = joblib.load(tmp_path / "model.joblib")
    scores = method.predict(reloaded, validation.observations, factors=["A", "C"],
                            directions={"A": 1, "C": -1})
    assert list(scores) == ["date", "asset", "A", "C"]
    assert scores.A.between(0, 1).all()
    np.testing.assert_allclose(scores.C, 0.5)
    assert model["models"]["A"]["classifier"] is None


def test_frozen_predict_reads_passed_factor_without_labels_or_other_factors(tmp_path):
    train, validation = _data("2019-01-02"), _data("2023-01-03")
    model = method.fit(train, validation, factors=["A"], directions={"A": 1},
                       output=tmp_path)
    state = model["models"]["A"]
    assert state["classifier"] is not None
    assert state["classifier"].n_features_in_ == len(method.FEATURES) == 7
    assert state["calibration"]["status"] == "fitted"
    observations = validation.observations.copy()
    observations.loc[0, "eligible"] = False
    original = method.predict(model, observations, factors=["A"], directions={"A": 1})
    assert len(original) == len(observations)
    assert original.A.iloc[0] == 0.5
    # Forbidden future information and another factor cannot change an A score.
    hostile = observations.assign(target=1e10, label_valid=False, label_end=pd.Timestamp("2099-01-01"),
                                  C=np.arange(len(observations)) * 1e10)
    repeated = method.predict(model, hostile, factors=["A"], directions={"A": 1},
                              history=validation.outcomes)
    np.testing.assert_array_equal(original.A, repeated.A)
    permuted = observations.copy()
    permuted["A"] = permuted.groupby("date")["A"].transform(
        lambda group: group.to_numpy()[::-1])
    changed = method.predict(model, permuted, factors=["A"], directions={"A": 1})
    assert not np.allclose(changed.A, original.A)
    shuffled = observations.sample(frac=1, random_state=9)
    shuffled_scores = method.predict(model, shuffled, factors=["A"], directions={"A": 1})
    np.testing.assert_allclose(
        original.sort_values(["date", "asset"]).A,
        shuffled_scores.sort_values(["date", "asset"]).A)


def test_training_pair_budget_is_deterministic_and_never_crosses_dates():
    table = _data("2019-01-02", periods=4).observations
    left, right = method._sample_pairs(table, 7, 64)
    repeated = method._sample_pairs(table, 7, 64)
    assert len(left) == 4 * 64
    assert (table.date.iloc[left].to_numpy() == table.date.iloc[right].to_numpy()).all()
    assert (left != right).all()
    assert len(set(zip(left, right))) == len(left)
    np.testing.assert_array_equal(left, repeated[0])
    np.testing.assert_array_equal(right, repeated[1])
