import pickle

import numpy as np
import pandas as pd

from factor_repair.data_provider import ResearchData
from factor_repair.methods.exploratory_d import (
    PeerRepair, _calibrated_rank, _fit_curve, _pava, _rank, fit, predict,
)


def _synthetic():
    rng = np.random.default_rng(341)
    dates = pd.to_datetime([f"{year}-{month:02d}-10" for year in range(2019, 2024)
                            for month in range(1, 13)])
    n = 256
    frame = pd.DataFrame({"date": np.repeat(dates, n),
                          "asset": np.tile([f"s{i:02d}" for i in range(n)], len(dates))})
    frame["eligible"] = True
    frame["A"] = rng.uniform(-1, 1, len(frame))
    peer = rng.choice([-0.8, 0.8], len(frame))
    for name in ["P", "Q", "R", "S"]:
        frame[name] = peer + rng.uniform(-0.1, 0.1, len(frame))
    target = 0.01 * (0.3 * frame.A + peer + rng.normal(0, 0.05, len(frame)))
    outcomes = frame[["date", "asset"]].copy()
    outcomes["target"] = target
    outcomes["label_end"] = frame.date + pd.Timedelta(days=1)
    outcomes["label_valid"] = True
    factors = {f: f for f in ["A", "P", "Q", "R", "S"]}

    def data(mask):
        return ResearchData("synthetic", frame.loc[mask].reset_index(drop=True),
                            outcomes.loc[mask].reset_index(drop=True), pd.DataFrame(),
                            factors, {}, {})

    return data(frame.date.dt.year < 2023), data(frame.date.dt.year == 2023)


def test_monotone_projection_and_peer_dependence():
    np.testing.assert_allclose(_pava([0, 3, 1, 4], [1, 1, 1, 1]), [0, 2, 2, 4])
    train, validation = _synthetic()
    factors = list(train.factors)
    directions = {f: 1 for f in factors}
    settled = train.observations.merge(train.outcomes, on=["date", "asset"])
    settled["_rank_target"] = _rank(settled.target, settled.date, settled.eligible)
    curve = _fit_curve(train.observations, settled, "A", factors, directions, 79)
    assert "A" not in curve.axes
    assert np.all(np.diff(curve.curves, axis=1) >= -1e-12)
    calibrated = _calibrated_rank(curve, validation.observations, "A", 1)
    y = validation.outcomes.target.to_numpy()
    a = validation.observations.A.to_numpy()
    assert np.corrcoef(calibrated, y)[0, 1] > np.corrcoef(a, y)[0, 1] + 0.2

    permuted = settled.copy()
    rng = np.random.default_rng(83)
    permuted["_rank_target"] = rng.permutation(permuted._rank_target.to_numpy())
    placebo = _fit_curve(train.observations, permuted, "A", factors, directions, 79)
    placebo_score = _calibrated_rank(placebo, validation.observations, "A", 1)
    assert np.corrcoef(calibrated, y)[0, 1] > np.corrcoef(placebo_score, y)[0, 1] + 0.2


def test_current_A_anchor_same_rows_pickling_and_future_invariance():
    train, validation = _synthetic()
    factors = list(train.factors)
    directions = {f: 1 for f in factors}
    settled = train.observations.merge(train.outcomes, on=["date", "asset"])
    settled["_rank_target"] = _rank(settled.target, settled.date, settled.eligible)
    curves = {f: _fit_curve(train.observations, settled, f, factors, directions, 79)
              for f in factors}
    model = PeerRepair(tuple(factors), directions, curves, {f: 0.5 for f in factors})
    observations = validation.observations.sample(frac=1, random_state=13).reset_index(drop=True)
    prediction = predict(model, observations, factors=factors, directions=directions)
    pd.testing.assert_frame_equal(prediction[["date", "asset"]], observations[["date", "asset"]])
    assert prediction.columns.tolist() == ["date", "asset"] + factors
    changed = observations.copy()
    changed.loc[0, "A"] += 0.05
    altered = predict(model, changed, factors=factors, directions=directions)
    assert altered.loc[0, "A"] - prediction.loc[0, "A"] >= 0.025 - 1e-12
    restored = pickle.loads(pickle.dumps(model))
    pd.testing.assert_frame_equal(prediction, predict(restored, observations, factors=factors,
                                                     directions=directions))
    first = observations[observations.date <= observations.date.min()].reset_index(drop=True)
    early = predict(model, first, factors=factors, directions=directions,
                    history=pd.DataFrame({"target": [1e30], "label_end": ["2099-01-01"]}))
    full_early = prediction[prediction.date == observations.date.min()].reset_index(drop=True)
    pd.testing.assert_frame_equal(early, full_early)


def test_fit_ignores_validation_outcomes_and_unsettled_training_labels():
    train, validation = _synthetic()
    # Include one observed training day whose target has not settled at validation.
    last = train.outcomes.date == train.outcomes.date.max()
    train.outcomes.loc[last, "label_end"] = validation.observations.date.min()
    factors = ["A", "P"]
    directions = {f: 1 for f in factors}
    original = fit(train, validation, factors=factors, directions=directions, seed=79)
    train.outcomes.loc[last, "target"] = 1e20
    validation.outcomes["target"] = -1e20
    changed = fit(train, validation, factors=factors, directions=directions, seed=79)
    assert original.blends == changed.blends
    assert original.selections == changed.selections
    pd.testing.assert_frame_equal(
        predict(original, validation.observations, factors=factors, directions=directions),
        predict(changed, validation.observations, factors=factors, directions=directions))
    assert original.blends["A"] > 0
