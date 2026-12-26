"""The study's 41 OHLCV factors, based on Microsoft Qlib Alpha158 v0.9.7."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


_FIELDS = ("open", "high", "low", "close", "volume")
_EPS = 1e-12
_STD_TOL = 2e-5


def _check_axes(frame: pd.DataFrame, close: pd.DataFrame, name: str) -> None:
    if not frame.index.equals(close.index) or not frame.columns.equals(close.columns):
        raise ValueError(f"{name} must have the same sessions and assets as close")


def _position(values: pd.DataFrame, *, maximum: bool) -> pd.DataFrame:
    """One-based position of the first extreme in each complete five-session window."""
    result = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    if len(values) >= 5:
        windows = np.lib.stride_tricks.sliding_window_view(values.to_numpy(), 5, axis=0)
        locate = np.argmax if maximum else np.argmin
        result.iloc[4:] = np.where(
            np.isfinite(windows).all(axis=-1), locate(windows, axis=-1) + 1, np.nan
        )
    return result


def _correlation(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    constant = (left.rolling(5).std() <= _STD_TOL) | (
        right.rolling(5).std() <= _STD_TOL
    )
    return left.rolling(5).corr(right).mask(constant)


def _change_shares(change: pd.DataFrame, prefix: str) -> dict[str, pd.DataFrame]:
    positive = change.clip(lower=0).rolling(5).sum()
    negative = (-change).clip(lower=0).rolling(5).sum()
    total = change.abs().rolling(5).sum() + _EPS
    return {
        f"{prefix}SUMP5": positive / total,
        f"{prefix}SUMN5": negative / total,
        f"{prefix}SUMD5": (positive - negative) / total,
    }


def alpha158_5day(wide: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return raw factors at each close, before trading lag, ranks or signs.

    Input frames have one row per local session and one column per security.
    The output follows the factor order in data/replay.json. Missing observations stay missing.
    """
    missing = set(_FIELDS).difference(wide)
    if missing:
        raise ValueError(f"Missing OHLCV fields: {sorted(missing)}")
    close = wide["close"]
    if not close.index.is_monotonic_increasing or not close.index.is_unique:
        raise ValueError("Sessions must be unique and in increasing order")
    if not close.columns.is_unique:
        raise ValueError("Asset identifiers must be unique")
    for field in _FIELDS:
        _check_axes(wide[field], close, field)
    opening, high, low, close, volume = (wide[field].astype(float) for field in _FIELDS)

    body = close - opening
    span = high - low
    upper = high - np.maximum(opening, close)
    lower = np.minimum(opening, close) - low
    offset = 2 * close - high - low

    # Regress the five closes on centered time (-2, -1, 0, 1, 2).
    prices = close.rolling(5)
    mean = prices.mean()
    std = prices.std(ddof=1)
    slope = sum((close.shift(lag) - mean) * (2 - lag) for lag in range(5)) / 10
    ss = sum((close.shift(lag) - mean).pow(2) for lag in range(5))
    highest, lowest = high.rolling(5).max(), low.rolling(5).min()
    imax, imin = _position(high, maximum=True), _position(low, maximum=False)
    ratio = close / close.shift(1)
    delta = close.diff()
    up = (delta > 0).astype(float).where(delta.notna()).rolling(5).mean()
    down = (delta < 0).astype(float).where(delta.notna()).rolling(5).mean()
    weighted = ((ratio - 1).abs() * volume).rolling(5)

    out = {
        "KMID": body / opening,
        "KLEN": span / opening,
        "KMID2": body / (span + _EPS),
        "KUP": upper / opening,
        "KUP2": upper / (span + _EPS),
        "KLOW": lower / opening,
        "KLOW2": lower / (span + _EPS),
        "KSFT": offset / opening,
        "KSFT2": offset / (span + _EPS),
        "OPEN0": opening / close,
        "HIGH0": high / close,
        "LOW0": low / close,
        "ROC5": close.shift(5) / close,
        "MA5": mean / close,
        "STD5": std / close,
        "BETA5": slope / close,
        "RSQR5": (10 * slope.pow(2) / ss).mask(std <= _STD_TOL),
        "RESI5": (close - mean - 2 * slope) / close,
        "MAX5": highest / close,
        "MIN5": lowest / close,
        "QTLU5": prices.quantile(0.8) / close,
        "QTLD5": prices.quantile(0.2) / close,
        "RANK5": prices.rank(pct=True),
        "RSV5": (close - lowest) / (highest - lowest + _EPS),
        "IMAX5": imax / 5,
        "IMIN5": imin / 5,
        "IMXD5": (imax - imin) / 5,
        "CORR5": _correlation(close, np.log(volume + 1)),
        "CORD5": _correlation(ratio, np.log(volume / volume.shift(1) + 1)),
        "CNTP5": up,
        "CNTN5": down,
        "CNTD5": up - down,
        **_change_shares(delta, ""),
        "VMA5": volume.rolling(5).mean() / (volume + _EPS),
        "VSTD5": volume.rolling(5).std() / (volume + _EPS),
        "WVMA5": weighted.std() / (weighted.mean() + _EPS),
        **_change_shares(volume.diff(), "V"),
    }
    return {
        name: value.replace([np.inf, -np.inf], np.nan) for name, value in out.items()
    }


def ranked_signals(
    wide: Mapping[str, pd.DataFrame],
    membership: pd.DataFrame,
    amount: pd.DataFrame,
    directions: Mapping[str, int] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return ranks and a common eligibility mask for orders at each open.

    Membership and traded value are unlagged. Omit directions for unsigned
    ranks if a downstream account simulation applies the signs itself.
    """
    raw = alpha158_5day(wide)
    close = wide["close"]
    _check_axes(membership, close, "membership")
    _check_axes(amount, close, "amount")
    if not all(pd.api.types.is_bool_dtype(dtype) for dtype in membership.dtypes):
        raise ValueError("membership must be a boolean frame")
    if directions is not None and (
        set(directions) != set(raw)
        or any(directions[name] not in (-1, 1) for name in raw)
    ):
        raise ValueError("directions must give a sign of -1 or +1 for each factor")

    complete = membership.fillna(False).astype(bool)
    for field in _FIELDS:
        complete &= np.isfinite(wide[field]) & (wide[field] > 0)
    for value in raw.values():
        complete &= np.isfinite(value)
    complete &= amount.rolling(20).mean().notna()
    complete &= close.pct_change(fill_method=None).rolling(20).std().notna()
    eligible = complete.fillna(False).shift(1, fill_value=False)

    count = eligible.sum(axis=1)
    denominator = (count - 1).where(count > 1)
    signals = {}
    for name, values in raw.items():
        ranks = values.shift(1).where(eligible).rank(axis=1, method="average")
        scaled = 2 * (ranks - 1).div(denominator, axis=0) - 1
        sign = 1 if directions is None else directions[name]
        # The historical replay reads ranked signals stored as float32.
        signals[name] = (scaled.fillna(0.0) * sign).astype("float32")
    return signals, eligible
