import numpy as np
import pandas as pd

from scripts.analysis.evaluate_market_specific_operations import (
    CANDIDATES,
    fit_direction_policy,
    fit_recent_mean_policy,
    raw_market_state,
)


def test_market_state_excludes_return_that_settles_at_next_quarter_open(tmp_path):
    market_root = tmp_path / "toy"
    market_root.mkdir()
    dates = pd.to_datetime([
        "2021-12-28", "2021-12-29", "2021-12-30", "2021-12-31",
    ])
    label_ends = pd.to_datetime([
        "2021-12-29", "2021-12-30", "2021-12-31", "2022-01-04",
    ])
    benchmark = [0.01, -0.02, 0.03, 0.50]
    rows = []
    for date, label_end, market_return in zip(dates, label_ends, benchmark):
        for asset_index in range(5):
            rows.append({
                "date": date,
                "label_end": label_end,
                "asset": f"A{asset_index}",
                "eligible": True,
                "benchmark_return": market_return,
            })
    pd.DataFrame(rows).to_parquet(market_root / "panel-2021.parquet", index=False)

    state = raw_market_state(tmp_path, ["toy"], 2021, 2021)
    assert state.loc[0, "state_quarter"] == "2021Q4"
    assert state.loc[0, "quarter"] == "2022Q1"
    expected = np.prod(1 + np.asarray(benchmark[:3])) - 1
    assert np.isclose(state.loc[0, "quarter_return"], expected)


def _history(values):
    rows = []
    for quarter, gains in values.items():
        for factor in ("A", "B"):
            for candidate, gain in zip(CANDIDATES, gains):
                rows.append({
                    "quarter": quarter, "factor": factor,
                    "candidate": candidate, "test_gain": gain,
                })
    return pd.DataFrame(rows)


def test_china_rule_uses_only_latest_two_completed_quarters():
    history = _history({
        "2021Q2": [9.0, 0.0, 0.0, 0.0],
        "2021Q3": [0.0, 2.0, 0.0, 0.0],
        "2021Q4": [0.0, 4.0, 0.0, 0.0],
        "2022Q1": [0.0, 0.0, 1.0, 0.0],
    })
    result = fit_recent_mean_policy(history, "2022Q1")
    assert result.loc[0, "candidate"] == CANDIDATES[1]
    assert result.loc[0, "evidence_quarters"] == "2021Q3|2021Q4"


def test_us_rule_matches_previous_quarter_market_direction():
    history = _history({
        "2021Q1": [0.0, 2.0, 0.0, 0.0],
        "2021Q2": [0.0, 4.0, 0.0, 0.0],
        "2021Q3": [0.0, 6.0, 0.0, 0.0],
        "2021Q4": [8.0, 0.0, 0.0, 0.0],
        "2022Q1": [0.0, 0.0, 1.0, 0.0],
    })
    state = pd.DataFrame({
        "quarter": ["2021Q1", "2021Q2", "2021Q3", "2021Q4", "2022Q1"],
        "quarter_return": [0.1, 0.2, 0.3, -0.1, 0.05],
    })
    result = fit_direction_policy(history, state, "2022Q1")
    assert result.loc[0, "candidate"] == CANDIDATES[1]
    assert result.loc[0, "market_direction"] == "up"
    assert result.loc[0, "evidence_quarters"] == "2021Q1|2021Q2|2021Q3"
