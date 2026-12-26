"""Single-condition and multiscale gates from archived shadow portfolio returns."""

import numpy as np
import pandas as pd

DIMENSIONS = ["liq5", "liq20", "liq60", "vol5", "vol20", "vol60"]
# This order also breaks ties.
CONDITIONS = {
    "liquidity_high_soft": "liq20_high",
    "liquidity_low_soft": "liq20_low",
    "volatility_high_soft": "vol20_high",
    "volatility_low_soft": "vol20_low",
}


def single_choices(returns, quarters):
    """Choose one condition from the last two completed quarters, or abstain."""
    gains = returns[list(CONDITIONS.values())].sub(returns.original, axis=0)
    gains.columns = list(CONDITIONS)
    choices = {}
    for quarter in quarters:
        evidence = gains.reindex([quarter - 2, quarter - 1])
        means = evidence.mean()
        choices[quarter] = (
            means.idxmax()
            if evidence.notna().all().all() and means.max() > 0
            else "original"
        )
    return pd.Series(choices)


def multiscale_weights(spreads):
    """Freeze the quarter's opening signal using evidence through t-2.

    Preserve the original treatment of missing shadow evidence at quarter
    boundaries. A return settling after the order quarter contributes zero.
    """
    quarters = spreads.index.to_period("Q")
    crossed = quarters != pd.DatetimeIndex(spreads.settlement_date).to_period("Q")
    history = spreads[DIMENSIONS].copy()
    history.loc[crossed] = 0
    mean = history.fillna(0).rolling(126).mean().shift(2)
    scale = mean.abs().expanding(250).quantile(0.9)
    weights = (mean / scale.where(scale > 0)).clip(-1, 1).fillna(0)
    weights = weights.groupby(quarters).transform("first")
    norm = weights.abs().sum(axis=1)
    return weights.div(norm.clip(lower=1), axis=0)


def load_gates(folder, market, spec):
    """Recompute both gates and compare to the archived quarterly decisions."""

    def read(path, **options):
        frame = pd.read_csv(path, **options)
        return frame.loc[frame.pop("market") == market]

    spreads = read(
        folder / "daily_spreads.csv",
        parse_dates=["order_date", "settlement_date"],
        index_col="order_date",
        float_precision="round_trip",
    )
    if (
        not spreads.index.is_monotonic_increasing
        or not spreads.index.is_unique
        or not np.isfinite(spreads[DIMENSIONS]).all().all()
        or not (spreads.settlement_date > spreads.index).all()
        or not np.array_equal(spreads.settlement_date.iloc[:-1], spreads.index[1:])
    ):
        raise ValueError(f"Invalid shadow account calendar or returns for {market}")
    returns = read(folder / "quarterly_returns.csv", index_col="quarter")
    returns.index = pd.PeriodIndex(returns.index, freq="Q")
    calendar = spreads.loc[spec["start"] :, "settlement_date"]
    quarters = calendar.index.to_period("Q").unique()
    choices = single_choices(returns, quarters)
    weights = multiscale_weights(spreads)
    check = read(folder / "gate_checks.csv", index_col="quarter")
    check.index = pd.PeriodIndex(check.index, freq="Q")
    if not choices.index.equals(check.index) or not (choices == check.candidate).all():
        raise ValueError(f"Single-condition gate changed for {market}")
    # The 46-month diagnostic archived a unit-L1 variant. The actual policy
    # only divides by L1 if L1 exceeds one.
    reference = check.loc["2022Q3":, DIMENSIONS]
    unit = weights.groupby(weights.index.to_period("Q")).first().loc[reference.index]
    unit = unit.div(unit.abs().sum(axis=1).replace(0, 1), axis=0)
    np.testing.assert_allclose(unit, reference, atol=1e-9, rtol=0)
    return calendar, choices, weights


def characteristics(close, amount):
    """Trailing liquidity and volatility available before the order open."""
    returns = close.pct_change(fill_method=None)
    features = {}
    for n in (5, 20, 60):
        features[f"liq{n}"] = amount.rolling(n).mean().shift(1)
        features[f"vol{n}"] = returns.rolling(n).std().shift(1)
    return features


def cross_rank(value, eligible):
    visible = value.where(eligible)
    n = visible.count(axis=1)
    ranks = visible.rank(axis=1, method="average")
    return (2 * (ranks - 1).div((n - 1).replace(0, np.nan), axis=0) - 1).fillna(0)


def stock_tilt(close, amount, eligible, weights):
    """Combine the six stock ranks with market-wide quarterly coefficients."""
    features = characteristics(close, amount)
    tilt = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for dim in DIMENSIONS:
        ranked = cross_rank(features.pop(dim), eligible).astype("float32")
        tilt += ranked.mul(weights[dim].reindex(close.index).fillna(0), axis=0)
    return tilt.astype("float32")
