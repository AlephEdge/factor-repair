import numpy as np
import pandas as pd

from scripts.analysis.evaluate_market_specific_operations import raw_market_state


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
                "regime": float(asset_index + date.day),
                "mark_return": (
                    0.25 if date == dates[-1]
                    else (-0.01 if asset_index == 0 else 0.01)
                ),
            })
    pd.DataFrame(rows).to_parquet(market_root / "panel-2021.parquet", index=False)

    state = raw_market_state(tmp_path, ["toy"], 2021, 2021)
    assert state.loc[0, "state_quarter"] == "2021Q4"
    assert state.loc[0, "quarter"] == "2022Q1"
    expected = np.prod(1 + np.asarray(benchmark[:3])) - 1
    assert np.isclose(state.loc[0, "quarter_return"], expected)
    # The unsettled final row has 100% positive breadth.  Settled rows have 80%.
    assert np.isclose(state.loc[0, "positive_stock_breadth"], 0.8)
