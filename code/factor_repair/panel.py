"""Read local factor panels and source bars. All paths are relative to data_root."""

import numpy as np
import pandas as pd

from .alpha158 import ranked_signals
from .gating import cross_rank


FIELDS = ["can_buy", "can_sell", "mark_return"]


def build_panel(wide, membership, amount, *, country, raw_open=None, raw_close=None):
    """Convert aligned daily matrices to a long panel, without applying signs.

    The two additional unadjusted price frames for China determine the
    board-specific opening limits. The last session supplies a valuation only.
    """
    if country not in ("us", "cn"):
        raise ValueError("country must be 'us' or 'cn'")
    close, opening = wide["close"], wide["open"]
    signals, eligible = ranked_signals(wide, membership, amount)
    for dim, name in [("liq20", "liquidity"), ("vol20", "volatility")]:
        values = amount if dim == "liq20" else close.pct_change(fill_method=None)
        trailing = (
            values.rolling(20).mean() if dim == "liq20" else values.rolling(20).std()
        )
        signals[name] = cross_rank(trailing.shift(1), eligible).astype("float32")
    trade = np.isfinite(opening) & (opening > 0)
    can_buy = can_sell = trade
    if country == "cn":
        for prices in (raw_open, raw_close):
            if (
                prices is None
                or not prices.index.equals(close.index)
                or not prices.columns.equals(close.columns)
            ):
                raise ValueError("China requires aligned raw_open and raw_close frames")
        rate = pd.DataFrame(0.1, index=close.index, columns=close.columns)
        for asset in close.columns:
            if asset.startswith(("688", "689")):
                rate[asset] = 0.2
            elif asset.startswith(("300", "301")):
                rate.loc[rate.index >= "2020-08-24", asset] = 0.2
        previous = raw_close.shift(1)
        upper = np.floor(previous * (1 + rate) * 100 + 0.5) / 100
        lower = np.floor(previous * (1 - rate) * 100 + 0.5) / 100
        can_buy = trade & (raw_open < upper - 0.001)
        can_sell = trade & (raw_open > lower + 0.001)
    # A carried mark never authorizes a fill.
    marks = opening.where(trade).ffill()
    mark_return = (marks.shift(-1) / marks - 1).fillna(0)
    dates = close.index
    n = len(close.columns)
    columns = dict(
        **signals,
        eligible=eligible,
        can_buy=can_buy,
        can_sell=can_sell,
        mark_return=mark_return,
    )
    return pd.DataFrame(
        {
            "date": dates[1:-1].repeat(n),
            "asset": np.tile(close.columns, len(dates[1:-1])),
            "feature_date": dates[:-2].repeat(n),
            "label_end": dates[2:].repeat(n),
            **{k: v.iloc[1:-1].to_numpy().ravel() for k, v in columns.items()},
        }
    )


def load_panel(root, market, names):
    folder = root / "panels" / market
    first = 2020 if market == "star50" else 2019
    paths = [folder / f"panel-{year}.parquet" for year in range(first, 2027)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing local panel {path}")
    columns = [
        "date",
        "asset",
        "eligible",
        "liquidity",
        "volatility",
        "label_end",
        "feature_date",
        *FIELDS,
        *names,
    ]
    frame = pd.concat(
        [pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True
    )
    for key in ("eligible", "can_buy", "can_sell"):
        if not pd.api.types.is_bool_dtype(frame[key]) or frame[key].isna().any():
            raise ValueError(f"Expected a non-missing boolean column: {key}")
        frame[key] = frame[key].astype(bool)
    return frame.sort_values(["date", "asset"])


def raw_close_amount(root, plan, market, assets):
    """Retain each source's price adjustment and volume conventions."""
    styles = root / "styles" / f"{market}.parquet"
    if not styles.is_file():
        raise FileNotFoundError(f"Missing local styles {styles}")
    raw = pd.read_parquet(styles, columns=["date", "asset", "close", "amount"])
    values = raw.pivot(index="date", columns="asset", values=["close", "amount"])
    values = values.sort_index().loc[plan["raw_start"] : plan["end"]]
    return tuple(values[k].reindex(columns=assets) for k in ("close", "amount"))


def write_inputs(
    root, market, wide, membership, amount, *, raw_open=None, raw_close=None
):
    """Prepare a single market from aligned daily DataFrames. See code/README.md."""
    from pathlib import Path

    root = Path(root)
    country = "us" if market in ("sp500", "nasdaq100") else "cn"
    panel = build_panel(
        wide,
        membership,
        amount,
        country=country,
        raw_open=raw_open,
        raw_close=raw_close,
    )
    folder = root / "panels" / market
    folder.mkdir(parents=True, exist_ok=True)
    first = 2020 if market == "star50" else 2019
    for year, rows in panel.groupby(panel.date.dt.year):
        if first <= year <= 2026:
            rows.to_parquet(folder / f"panel-{year}.parquet", index=False)
    close = wide["close"]
    keys = pd.MultiIndex.from_product(
        [close.index, close.columns], names=["date", "asset"]
    )
    bars = pd.DataFrame(
        {"close": close.to_numpy().ravel(), "amount": amount.to_numpy().ravel()},
        index=keys,
    )
    styles = root / "styles"
    styles.mkdir(parents=True, exist_ok=True)
    bars.reset_index().to_parquet(styles / f"{market}.parquet", index=False)
