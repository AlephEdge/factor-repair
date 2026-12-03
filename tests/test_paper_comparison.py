"""Regression checks for the three quarterly repairs evaluated alongside gating."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from factor_repair.methods.peer_and_tail import candidates, peer_geometry
from scripts.run_paper_comparison import select_quarterly_repairs


def test_peer_copies_are_excluded_and_calibration_weights_dates_equally():
    first = np.array([[1.0, 1.0, 0.0], [-1.0, -1.0, 1.0]])
    second = np.array([[0.5, 0.5, 0.1], [0.2, 0.2, 0.3], [0.1, 0.1, 0.4]])
    geometry = peer_geometry([first, second], ["a", "copy", "peer"])
    mean, _, coefficients = geometry
    np.testing.assert_allclose(mean, (first.mean(axis=0) + second.mean(axis=0)) / 2)
    assert not coefficients[:, 1, 0].any()
    assert not coefficients[:, 0, 1].any()
    scored = candidates(first, geometry)
    np.testing.assert_array_equal(scored[0], first)
    np.testing.assert_allclose(scored[1], np.minimum(first, 0.9))
    np.testing.assert_allclose(scored[6], first - 2 * np.maximum(first - 0.9, 0))


def test_no_historical_gain_preserves_all_three_original_scores():
    a = np.array([[-1.0, 1.0], [0.0, -0.5], [1.0, 0.0]])
    ids = np.arange(3)
    fields = dict(
        can_buy=np.ones(3, bool),
        can_sell=np.ones(3, bool),
        stale_mark=np.zeros(3, bool),
        mark_return=np.zeros(3),
        benchmark_return=0.0,
    )
    days = [(date, ids, a, fields) for date in pd.date_range("2020-01-01", periods=4)]
    cfg = SimpleNamespace(
        topk=2, n_drop=1, investment_fraction=1.0, buy_cost_bps=0.0, sell_cost_bps=0.0
    )
    names = ["a", "b"]
    cap, fold, masks = select_quarterly_repairs(
        days, peer_geometry([a], names), names, cfg, len(ids)
    )
    np.testing.assert_array_equal(cap, [1.0, 1.0])
    np.testing.assert_array_equal(fold, [1.0, 1.0])
    np.testing.assert_array_equal(masks, [0, 0])
