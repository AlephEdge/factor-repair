"""Small deterministic fixtures shared by current tests."""

from factor_repair.config import Config
import numpy as np
import pandas as pd


def demo_config() -> Config:
    return Config(
        factors={
            "momentum": "Synthetic price continuation",
            "reversal": "Synthetic short-term reversal",
        },
        features={
            "regime": "Known market state",
            "liquidity": "Known liquidity state",
        },
    )


def bars_fixture():
    rng = np.random.default_rng(8)
    dates = pd.bdate_range("2015-01-01", periods=120)
    parts = []
    for i in range(6):
        close = 50 * np.exp(np.cumsum(rng.normal(0, .01, len(dates))))
        opening = close * np.exp(rng.normal(0, .003, len(dates)))
        parts.append(pd.DataFrame({
            "date": dates, "asset": f"S{i}", "open": opening,
            "high": np.maximum(opening, close) * 1.01,
            "low": np.minimum(opening, close) * .99,
            "close": close,
            "volume": rng.integers(10000, 100000, len(dates)),
        }))
    return pd.concat(parts, ignore_index=True)
