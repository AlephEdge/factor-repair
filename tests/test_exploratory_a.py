"""Mechanism, original-factor dependence, and point-in-time tests for direction A."""
from dataclasses import replace
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from factor_repair.methods.exploratory_a import (
    RIDGE, StyleDecontamination, _raw_signals, _selection, _settled_inputs, predict,
)


def observations():
    rng = np.random.default_rng(87)
    n = 80
    liquidity = np.linspace(-1, 1, n)
    volatility = rng.uniform(-1, 1, n)
    frame = pd.DataFrame(dict(date=pd.Timestamp("2022-06-01"),
                              asset=[f"stock{i:03}" for i in range(n)], eligible=True,
                              liquidity=liquidity, volatility=volatility,
                              A=0.8 * liquidity + 0.2 * rng.normal(size=n),
                              C=rng.normal(size=n)))
    return frame


def model(rho=0.75):
    return StyleDecontamination(rho, rho, ("A", "C"), {"A": 1, "C": -1}, True, {}, {})


def test_known_nuisance_component_is_partially_removed():
    obs = observations()
    result = predict(model(), obs, factors=["A", "C"], directions={"A": 1, "C": -1})
    assert abs(np.cov(result.A, obs.liquidity)[0, 1]) < abs(np.cov(obs.A, obs.liquidity)[0, 1])
    assert np.corrcoef(result.A, obs.A)[0, 1] > 0.5
    # Independently compute the stated fixed ridge projection.
    l, v = obs.liquidity.to_numpy(), obs.volatility.to_numpy()
    z = np.column_stack([l, v, l*v, l*l, v*v])
    z = (z-z.mean(axis=0))/z.std(axis=0)
    a = obs.A.to_numpy()
    expected = a - .75*z @ np.linalg.solve(z.T@z+RIDGE*len(z)*np.eye(5), z.T@(a-a.mean()))
    np.testing.assert_allclose(result.A, expected, rtol=1e-12, atol=1e-12)


def test_zero_factor_and_positive_own_stock_dependence():
    obs = observations()
    zeros = obs.assign(A=0.0)
    np.testing.assert_array_equal(predict(model(), zeros, factors=["A"], directions={"A": 1}).A, 0.)
    before = predict(model(), obs, factors=["A"], directions={"A": 1}).A
    after_obs = obs.copy()
    after_obs.loc[14, "A"] += 1e-5
    after = predict(model(), after_obs, factors=["A"], directions={"A": 1}).A
    derivative = (after.iloc[14]-before.iloc[14])/1e-5
    assert .25-1e-9 <= derivative <= 1.+1e-9
    assert not np.allclose(before, after, atol=1e-8)


def test_factor_map_cannot_erase_any_original_cross_section_direction():
    obs = observations()
    n = len(obs)
    basis_predictions = []
    for i in range(n):
        changed = obs.assign(A=np.eye(n)[i])
        basis_predictions.append(predict(model(), changed, factors=["A"], directions={"A": 1}).A)
    eigenvalues = np.linalg.eigvalsh(np.asarray(basis_predictions).T)
    assert eigenvalues.min() >= .25-1e-10
    assert eigenvalues.max() <= 1.+1e-10


def test_no_outcome_history_or_future_cross_section_dependence():
    obs = observations()
    expected = predict(model(), obs, factors=["A", "C"], directions={"A": 1, "C": -1})
    contaminated = obs.assign(target=np.arange(len(obs))*1e10, label_valid=False,
                              label_end=pd.Timestamp("2099-01-01"), mark_return=-0.99)
    future = obs.assign(date=pd.Timestamp("2099-01-01"), A=1e9, liquidity=-1e9)
    actual = predict(model(), contaminated, factors=["A", "C"], directions={"A": 1, "C": -1},
                     history=pd.concat([contaminated, future]))
    pd.testing.assert_frame_equal(actual, expected)
    appended = predict(model(), pd.concat([contaminated, future], ignore_index=True),
                       factors=["A", "C"], directions={"A": 1, "C": -1})
    pd.testing.assert_frame_equal(appended.iloc[:len(obs)].reset_index(drop=True), expected)


def test_row_permutation_pickle_and_ineligible_fit_exclusion():
    obs = observations()
    base = predict(model(), obs, factors=["A", "C"], directions={"A": 1, "C": -1})
    shuffled = obs.sample(frac=1., random_state=9)
    restored = pickle.loads(pickle.dumps(model()))
    actual = predict(restored, shuffled, factors=["A", "C"], directions={"A": 1, "C": -1})
    pd.testing.assert_frame_equal(actual.sort_values("asset").reset_index(drop=True), base)
    inactive = obs.iloc[[0]].assign(asset="inactive", eligible=False, A=1e8, liquidity=1e8, volatility=-1e8)
    extended = predict(model(), pd.concat([obs, inactive], ignore_index=True),
                       factors=["A", "C"], directions={"A": 1, "C": -1})
    pd.testing.assert_frame_equal(extended.iloc[:len(obs)], base)
    assert len(extended) == len(obs)+1 and np.isfinite(extended[["A", "C"]]).all().all()


def test_settlement_filter_removes_complete_dates_and_later_years():
    obs = pd.concat([observations().assign(date=pd.Timestamp(date))
                     for date in ["2022-12-28", "2022-12-29", "2022-12-30", "2024-01-02"]], ignore_index=True)
    outcomes = obs[["date", "asset"]].assign(label_end=obs.date+pd.Timedelta(days=1), target=0., label_valid=True)
    # A single unsettled asset makes the entire valuation date unavailable.
    outcomes.loc[outcomes.date.eq(pd.Timestamp("2022-12-29")) & outcomes.asset.eq("stock000"), "label_end"] = pd.Timestamp("2023-01-01")
    outcomes.loc[outcomes.date.eq(pd.Timestamp("2022-12-30")), "label_end"] = pd.Timestamp("2023-01-01")
    data = SimpleNamespace(observations=obs, outcomes=outcomes, execution=obs[["date", "asset"]])
    actual, execution, labels = _settled_inputs(data, "2019-01-01", "2022-12-31", "2023-01-01")
    assert actual.date.unique().tolist() == [pd.Timestamp("2022-12-28")]
    assert len(actual) == len(execution) == len(labels) == 80


def test_block_selection_is_global_and_penalizes_instability():
    rows = []
    # .25 wins consistently; .75 has a larger mean but extreme annual instability.
    returns = {"0.0": [0., 0., 0., 0.], "0.25": [.01]*4,
               "0.5": [0., 0., 0., 0.], "0.75": [.2, -.1, -.1, .1]}
    for method, values in returns.items():
        rows.extend(dict(method=method, date=pd.Timestamp(f"{2019+i}-06-01"), net_return=value)
                    for i, value in enumerate(values))
    selected, records = _selection(pd.DataFrame(rows))
    assert selected == .25 and len(records) == 4


def test_identity_and_invalid_inputs():
    obs = observations()
    result = predict(replace(model(), rho=0.), obs, factors=["A", "C"], directions={"A": 1, "C": -1})
    np.testing.assert_array_equal(result.A, obs.A)
    np.testing.assert_array_equal(result.C, -obs.C)
    with pytest.raises(ValueError, match="liquidity"):
        predict(model(), obs.drop(columns="liquidity"), factors=["A"], directions={"A": 1})
    with pytest.raises(ValueError, match="finite"):
        predict(model(), obs.assign(A=np.nan), factors=["A"], directions={"A": 1})
