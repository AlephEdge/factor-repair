from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import spearmanr

from factor_repair.data_provider import ResearchData
from factor_repair.methods import refined_error_correction as method


def _data(start, days=30, seed=11):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for day in pd.bdate_range(start, periods=days):
        for index, value in enumerate(np.linspace(-1, 1, 14)):
            asset = f"stock_{index:02d}"
            rows.append(dict(date=day, asset=asset, eligible=index != 13,
                             A=value, B=np.sin(value), volatility=float(rng.normal())))
            labels.append(dict(date=day, asset=asset,
                               target=-value*value + 0.05*value + rng.normal(scale=0.012),
                               label_end=day+pd.offsets.BDay(), label_valid=True))
    observations = pd.DataFrame(rows)
    outcomes = pd.DataFrame(labels)
    return ResearchData("synthetic", observations, outcomes,
                        pd.DataFrame({"not_an_input": [object()]}),
                        {"A": "factor A", "B": "factor B"},
                        {"volatility": "observed risk rank"}, {})


@pytest.fixture
def fitted(tmp_path):
    train, validation = _data("2020-01-01", 40), _data("2021-01-01", 20, 12)
    model = method.fit(train, validation, factors=["A"], directions={"A": 1},
                       output=tmp_path/"model", seed=4)
    return train, validation, model


def test_mechanism_learns_nonmonotone_ranking_errors(fitted):
    train, validation, model = fitted
    assert model["correction_strength"] > 0
    record = model["metadata"]["factor_diagnostics"]["A"]
    assert record["train_full_correction_log_loss"] < record["train_baseline_log_loss"] - 0.05
    prediction = method.predict(model, validation.observations, factors=["A"], directions={"A": 1})
    table = prediction.merge(validation.outcomes, on=["date", "asset"])
    table = table.merge(validation.observations[["date", "asset", "eligible"]], on=["date", "asset"])
    correlations = table[table.eligible].groupby("date").apply(
        lambda frame: spearmanr(frame.A, frame.target).statistic)
    assert correlations.mean() > 0.9
    # A learned scalar utility induces reciprocal probabilities and never a
    # strict preference cycle.  This is the actual replacement mechanism.
    z, x = method._observed_design(validation.observations, "A", 1)
    state = model["models"]["A"]
    utility = state["baseline_strength"]*z + model["correction_strength"]*x @ state["correction"]
    a, b, c = np.argsort(utility[:13])[[1, 6, 11]]
    assert expit(utility[a]-utility[b]) + expit(utility[b]-utility[a]) == pytest.approx(1)
    assert utility[c] > utility[b] > utility[a]


def test_settlement_poisoning_and_execution_are_ignored(fitted, tmp_path):
    train, validation, model = fitted
    changed_train, changed_validation = deepcopy(train), deepcopy(validation)
    for data in [changed_train, changed_validation]:
        unsettled = data.outcomes.label_end > data.observations.date.max()
        assert unsettled.any()
        data.outcomes.loc[unsettled, "target"] = 1e90
        data.execution = pd.DataFrame({"target": [-1e90]})
    repeated = method.fit(changed_train, changed_validation, factors=["A"], directions={"A": 1},
                          output=tmp_path/"repeated", seed=4)
    np.testing.assert_array_equal(model["models"]["A"]["correction"], repeated["models"]["A"]["correction"])
    assert repeated["correction_strength"] == model["correction_strength"]
    assert repeated["metadata"]["selection"] == model["metadata"]["selection"]
    for data, key in [(train, "train"), (validation, "validation")]:
        assert pd.Timestamp(model["metadata"][key]["label_end_interval"]["end"]) <= data.observations.date.max()


def test_normalization_universe_never_uses_future_label_validity():
    data = _data("2020-01-01", 3)
    z_before, x_before = method._observed_design(data.observations, "A", 1)
    data.outcomes.loc[data.outcomes.asset == "stock_00", "label_valid"] = False
    settled = method._settled(data)
    assert "stock_00" not in set(settled.asset)
    z_after, x_after = method._observed_design(data.observations, "A", 1)
    np.testing.assert_array_equal(z_before, z_after)
    np.testing.assert_array_equal(x_before, x_after)
    assert z_after[0] == -1  # still participates in the observed universe


def test_prediction_shape_identity_locality_and_pickling(fitted, tmp_path):
    _, validation, model = fitted
    observations = validation.observations
    expected = method.predict(model, observations, factors=["A"], directions={"A": 1})
    assert expected.columns.tolist() == ["date", "asset", "A"]
    pd.testing.assert_frame_equal(expected[["date", "asset"]], observations[["date", "asset"]])
    assert expected.A.between(0, 1).all()
    assert expected.loc[~observations.eligible, "A"].eq(0.5).all()
    permuted = observations.sample(frac=1, random_state=2).reset_index(drop=True)
    permuted["B"] = np.nan  # another factor is not an input to A's repair
    actual = method.predict(model, permuted, factors=["A"], directions={"A": 1},
                            history=pd.DataFrame({"target": [np.inf]}))
    pd.testing.assert_frame_equal(expected.sort_values(["date", "asset"]).reset_index(drop=True),
                                  actual.sort_values(["date", "asset"]).reset_index(drop=True))
    first_date = observations.date.min()
    early = observations.loc[observations.date == first_date].reset_index(drop=True)
    early_prediction = method.predict(model, early, factors=["A"], directions={"A": 1})
    pd.testing.assert_frame_equal(expected.loc[expected.date == first_date].reset_index(drop=True), early_prediction)
    path = tmp_path/"pickle.joblib"
    joblib.dump(model, path)
    pd.testing.assert_frame_equal(expected, method.predict(joblib.load(path), observations,
                                                          factors=["A"], directions={"A": 1}))


def test_ties_constant_factor_and_zero_correction_preserve_identity(fitted):
    _, validation, model = fitted
    observations = validation.observations.copy()
    native = deepcopy(model)
    native["correction_strength"] = 0.0
    prediction = method.predict(native, observations, factors=["A"], directions={"A": 1})
    for _, frame in observations[observations.eligible].groupby("date"):
        ranks = frame.A.rank(method="average")
        expected = (ranks-1)/(len(frame)-1)
        np.testing.assert_allclose(prediction.loc[frame.index, "A"], expected)
    observations["A"] = 3.0
    assert method.predict(model, observations, factors=["A"], directions={"A": 1}).A.eq(0.5).all()
    observations.loc[observations.asset.isin(["stock_00", "stock_01"]), "A"] = -2.0
    prediction = method.predict(model, observations, factors=["A"], directions={"A": 1})
    tied = prediction[prediction.asset.isin(["stock_00", "stock_01"])]
    assert tied.groupby("date").A.nunique().eq(1).all()


def test_rejects_duplicate_keys_direction_changes_and_missing_context(fitted):
    _, validation, model = fitted
    observations = validation.observations
    with pytest.raises(ValueError, match="Duplicate"):
        method.predict(model, pd.concat([observations, observations.iloc[:1]]), factors=["A"], directions={"A": 1})
    with pytest.raises(ValueError, match="direction differs"):
        method.predict(model, observations, factors=["A"], directions={"A": -1})
    with pytest.raises(ValueError, match="Missing observed"):
        method.predict(model, observations.drop(columns="volatility"), factors=["A"], directions={"A": 1})


def test_all_supplied_factors_return_in_requested_order(tmp_path):
    train, validation = _data("2020-01-01", 8), _data("2021-01-01", 5)
    directions = {"A": 1, "B": -1}
    model = method.fit(train, validation, factors=["A", "B"], directions=directions,
                       output=tmp_path/"multiple", seed=5)
    prediction = method.predict(model, validation.observations, factors=["B", "A"], directions=directions)
    assert prediction.columns.tolist() == ["date", "asset", "B", "A"]
    assert prediction.shape == (len(validation.observations), 4)
    altered = validation.observations.copy()
    altered["B"] = altered.B.sample(frac=1, random_state=3).to_numpy()
    changed = method.predict(model, altered, factors=["B", "A"], directions=directions)
    np.testing.assert_array_equal(prediction.A, changed.A)
