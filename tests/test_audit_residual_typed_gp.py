import numpy as np
import pandas as pd

from scripts.analysis.audit_residual_typed_gp import (
    circular_block_bootstrap,
    country_robustness,
    quarter_diagnostics,
    universe_robustness,
)


def test_circular_block_bootstrap_is_seeded_and_preserves_zero():
    values = np.zeros(7)
    first = circular_block_bootstrap(
        values, block_quarters=4, replicates=50,
        rng=np.random.default_rng(19))
    second = circular_block_bootstrap(
        values, block_quarters=4, replicates=50,
        rng=np.random.default_rng(19))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, np.zeros(50))


def test_quarter_and_country_diagnostics_use_log_relative_wealth():
    quarters = ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
    residual = np.array([0.02, -0.01, 0.03, 0.00])
    original = np.array([0.00, -0.015, 0.015, -0.005])
    baseline = np.array([0.01, -0.02, 0.01, 0.00])
    quarterly = pd.DataFrame({
        "country": "china",
        "policy": "residual_typed_gp",
        "quarter": quarters,
        "return_": residual,
        "original_return": original,
        "gain": residual - original,
        "market_state_return": baseline,
        "gain_vs_market_state": residual - baseline,
    })
    operations = pd.DataFrame({
        "country": "china",
        "quarter": quarters,
        "improved": [False, True, True, False],
        "selected_mode": ["identity", "and", "and", "identity"],
        "selected_intensity": [0, 0.125, 0.25, 0],
        "selected_nodes": [9, 21, 22, 9],
        "selected_depth": [5, 6, 7, 5],
        "selected_relative_program_id": ["i", "a", "b", "i"],
        "selected_raw_predicted_gain": [0, 0.002, 0.003, 0],
        "selected_lower_bound_score": [0, 0.001, 0.002, 0],
        "selected_adjusted_score": [0, 0.0001, 0.0007, 0],
        "selected_win_rate": [0, 2 / 3, 1, 0],
        "decision_quarter_index": [8097, 8098, 8099, 8100],
    })
    detail = quarter_diagnostics(quarterly, operations)
    expected_log = np.log1p(residual) - np.log1p(baseline)
    expected_primary_log = np.log1p(residual) - np.log1p(original)
    np.testing.assert_allclose(detail.log_relative_contribution, expected_log)
    np.testing.assert_allclose(
        detail.primary_log_relative_contribution, expected_primary_log)
    summary_a = country_robustness(
        detail, seed=23, block_quarters=2, replicates=200)
    summary_b = country_robustness(
        detail, seed=23, block_quarters=2, replicates=200)
    pd.testing.assert_frame_equal(summary_a, summary_b)
    row = summary_a.iloc[0]
    assert row.active_quarters == 2
    assert row.active_positive_quarters == 2
    assert np.isclose(row.relative_wealth_gain, np.expm1(expected_log.sum()))
    assert np.isclose(
        row.primary_relative_wealth_gain,
        np.expm1(expected_primary_log.sum()))
    assert np.isclose(
        row.primary_total_return_delta,
        np.prod(1 + residual) - np.prod(1 + original))
    assert row.primary_baseline_policy == "original"
    assert row.mechanism_baseline_policy == "market_state"
    assert row.bootstrap_seed == 23
    assert row.bootstrap_replicates == 200
    assert row.bootstrap_block_quarters == 2


def test_universe_robustness_labels_primary_and_mechanism_deltas():
    rows = []
    returns = {
        "original": [0.01, 0.00],
        "market_state": [0.02, 0.00],
        "residual_typed_gp": [0.03, 0.00],
    }
    for policy, net_returns in returns.items():
        for date, net_return in zip(["2024-01-02", "2024-01-03"], net_returns):
            rows.append({
                "country": "china",
                "market": "csi300",
                "date": date,
                "policy": policy,
                "net_return": net_return,
                "benchmark_return": 0.0,
                "turnover": 0.1,
                "cost": 0.001,
            })
    result = universe_robustness(pd.DataFrame(rows)).iloc[0]
    assert result.primary_baseline_policy == "original"
    assert result.mechanism_baseline_policy == "market_state"
    assert np.isclose(result.primary_delta_total_return, 0.02)
    assert np.isclose(result.mechanism_delta_total_return, 0.01)
    assert np.isclose(result.delta_total_return, 0.01)
