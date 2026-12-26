"""Unit and archive checks. No security-level data or network are required."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from factor_repair.execution import Account, Settings
from factor_repair.panel import build_panel
from factor_repair.gating import (
    DIMENSIONS,
    load_gates,
    multiscale_weights,
    single_choices,
)
from factor_repair.replay import METHODS, prepare_days, score_variants
from factor_repair.repairs import (
    peer_geometry,
    select_quarterly_repairs,
    select_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]


def fields(n):
    return {
        "can_buy": np.ones(n, bool),
        "can_sell": np.ones(n, bool),
        "mark_return": np.zeros(n),
    }


def test_stable_ties_voluntary_exit_quota_and_blocked_sale():
    account = Account(1, 4, Settings(2, 1, 0.0, 0.0))
    order = np.arange(4)
    trade = fields(4)
    account.step(np.array([[3, 2, 2, 1]]), order, trade)
    np.testing.assert_allclose(account.holdings[0], [0.5, 0.5, 0, 0])
    account.step(np.array([[0, 1, 2, 3]]), order, trade)
    np.testing.assert_allclose(account.holdings[0], [0, 0.5, 0, 0.5])
    # An ineligible name cannot be liquidated until the sale is feasible.
    trade["can_sell"][1] = False
    account.step(np.array([[1, 2, 3]]), np.array([0, 2, 3]), trade)
    np.testing.assert_allclose(account.holdings[0], [0, 0.5, 0, 0.5])
    trade["can_sell"][1] = True
    account.step(np.array([[1, 2, 3]]), np.array([0, 2, 3]), trade)
    np.testing.assert_allclose(account.holdings[0], [0, 0, 0.5, 0.5])


def test_net_returns_include_fees_and_flat_ranking_exit():
    account = Account(1, 2, Settings(1, 1))
    trade = fields(2)
    trade["mark_return"][0] = 0.1
    net = account.step(np.array([[1, 0]]), np.arange(2), trade)
    np.testing.assert_allclose(net, [1.1 / 1.0005 - 1])
    net = account.step(np.zeros((1, 2)), np.arange(2), trade)
    np.testing.assert_allclose(net, [-0.0015])


def test_shared_calendar_and_gate_decisions():
    plan = json.loads((ROOT / "configs/replay.json").read_text())
    assert len(plan["factors"]) == 41
    count = 0
    for market, spec in plan["markets"].items():
        dates, choices, weights = load_gates(ROOT / "inputs" / market, spec)
        count += len(choices)
        assert dates.iloc[-1] == pd.Timestamp("2026-05-29")
        assert weights.abs().sum(axis=1).max() < 1 + 1e-12
        assert weights.groupby(weights.index.to_period("Q")).nunique().max().max() == 1
    assert count == 154


def test_gates_ignore_unsettled_or_current_evidence():
    returns = pd.DataFrame(
        {
            "original": [0, 0, 0],
            "liq20_high": [0.1, 0.2, -0.9],
            "liq20_low": [0, 0, 0.9],
            "vol20_high": [0, 0, 0],
            "vol20_low": [0, 0, 0],
        },
        index=pd.period_range("2021Q1", periods=3, freq="Q"),
    )
    assert single_choices(returns, returns.index).tolist() == [
        "original",
        "original",
        "liquidity_high_soft",
    ]
    dates = pd.bdate_range("2018-01-01", "2020-01-31")
    spreads = pd.DataFrame(0.01, index=dates, columns=DIMENSIONS)
    spreads["settlement_date"] = dates + pd.offsets.BDay()
    weights = multiscale_weights(spreads)
    spreads.loc["2019-12-31":, DIMENSIONS] = -0.1
    pd.testing.assert_frame_equal(multiscale_weights(spreads), weights)
    np.testing.assert_allclose(weights.iloc[-1], np.full(6, 1 / 6))


def test_peer_copies_excluded_and_calibration_weights_dates_equally():
    first = np.array([[1.0, 1.0, 0.0], [-1.0, -1.0, 1.0]])
    second = np.array([[0.5, 0.5, 0.1], [0.2, 0.2, 0.3], [0.1, 0.1, 0.4]])
    mean, _, coefficients = peer_geometry([first, second], ["a", "copy", "peer"])
    np.testing.assert_allclose(mean, (first.mean(axis=0) + second.mean(axis=0)) / 2)
    assert not coefficients[:, 1, 0].any()
    assert not coefficients[:, 0, 1].any()


def test_quarterly_identity_and_score_maps():
    a = np.array([[-1.0, 1.0], [0.0, -0.5], [1.0, 0.0]])
    names = ["a", "b"]
    days = [
        (date, np.arange(3), a, fields(3))
        for date in pd.date_range("2020-01-01", periods=4)
    ]
    geometry = peer_geometry([a], names)
    cap, fold, masks = select_quarterly_repairs(
        days, geometry, names, Settings(2, 1, 0.0, 0.0), 3
    )
    np.testing.assert_array_equal(cap, [1.0, 1.0])
    np.testing.assert_array_equal(fold, [1.0, 1.0])
    np.testing.assert_array_equal(masks, [0, 0])
    scores = score_variants(
        a, np.array([1, 0, 0]), np.array([1, 0, -1]), geometry, 0.9, 0.9, masks
    )
    assert len(scores) == len(METHODS) == 6
    np.testing.assert_allclose(scores[1][:, 0], [-1.5, 0, 1])
    np.testing.assert_allclose(scores[2][:, 0], [-1.5, 0, 0.5])
    np.testing.assert_allclose(scores[3][:, 0], [-1, 0, 0.9])
    np.testing.assert_allclose(scores[4][:, 0], [-1, 0, 0.8])
    np.testing.assert_allclose(scores[5], a)
    history = np.zeros((6, 3, 2))
    history[3, :, 0] = 0.02
    np.testing.assert_array_equal(select_thresholds(history), [0.7, 1.0])


def test_order_day_features_rejected():
    date = pd.Timestamp("2025-01-02")
    frame = pd.DataFrame(
        {
            "date": [date],
            "feature_date": [date],
            "label_end": [date + pd.Timedelta(days=1)],
        }
    )
    calendar = pd.Series([frame.label_end.iloc[0]], index=[date])
    with pytest.raises(ValueError, match="timestamps"):
        prepare_days(frame, None, [], [], calendar, None, None)


def test_panel_builder_uses_only_lagged_features_and_observed_fills():
    dates = pd.bdate_range("2020-09-01", periods=32)
    columns = ["688001.SS", "000001.SZ"]
    rng = np.random.default_rng(41)
    close = pd.DataFrame(rng.uniform(9, 11, size=(32, 2)), index=dates, columns=columns)
    opening = close.copy()
    opening.iloc[-2, 0] = np.nan
    volume = pd.DataFrame(
        rng.uniform(1, 20, size=(32, 2)), index=dates, columns=columns
    )
    wide = dict(close=close, open=opening, high=close + 1, low=close - 1, volume=volume)
    raw_close = pd.DataFrame(10.0, index=dates, columns=columns)
    raw_open = raw_close.copy()
    # A 10% opening gap is a limit for the Shenzhen main board but not STAR.
    raw_open.iloc[-3] = 11.0
    panel = build_panel(
        wide,
        close.notna(),
        volume * close,
        country="cn",
        raw_open=raw_open,
        raw_close=raw_close,
    )
    before = panel[panel.date == dates[-3]]
    assert before.can_buy.tolist() == [True, False]
    assert before.mark_return.iloc[0] == 0.0
    final = panel[panel.date == dates[-2]]
    assert final.eligible.all() and not final.can_sell.iloc[0]
    assert final.feature_date.eq(dates[-3]).all()
    assert final.label_end.eq(dates[-1]).all()
    np.testing.assert_allclose(
        final.mark_return.iloc[0], opening.iloc[-1, 0] / opening.iloc[-3, 0] - 1
    )
