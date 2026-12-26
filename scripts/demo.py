"""Follow a synthetic stock from prices to a target list under all five repairs.

Use a small artificial market with no missing sessions or blocked trades. Reuse
the archived Nasdaq 100 gates as fixed inputs and fit the other three repairs
on synthetic history. Only the example accounts begin with cash in 2024Q1.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factor_repair.alpha158 import ranked_signals
from factor_repair.execution import Account, Settings
from factor_repair.gating import (
    CONDITIONS,
    characteristics,
    cross_rank,
    load_gates,
    stock_tilt,
)
from factor_repair.repairs import peer_geometry, select_quarterly_repairs
from factor_repair.replay import METHODS, score_variants


def synthetic_bars(dates, count=30):
    """Generate adjusted prices and volumes for a constant universe."""
    rng = np.random.default_rng(41)
    assets = [f"S{i:02}" for i in range(1, count + 1)]

    def shocks(scale):
        return pd.DataFrame(
            rng.normal(0, scale, (len(dates), count)), index=dates, columns=assets
        )

    close = 100 * np.exp(shocks(0.015).cumsum())
    opening = close * np.exp(shocks(0.006))
    high = np.maximum(opening, close) * (1 + shocks(0.005).abs())
    low = np.minimum(opening, close) / (1 + shocks(0.005).abs())
    volume = 100000 * np.exp(shocks(0.5))
    return dict(open=opening, high=high, low=low, close=close, volume=volume)


def demo():
    plan = json.loads((ROOT / "configs/replay.json").read_text())
    signs = {item["name"]: item["direction"] for item in plan["factors"]}
    names = list(signs)
    orders, choices, weights = load_gates(
        ROOT / "inputs/nasdaq100", plan["markets"]["nasdaq100"]
    )
    dates = orders.loc["2023-03":"2024-04"].index
    bars = synthetic_bars(dates)
    opening, close = bars["open"], bars["close"]
    amount = close * bars["volume"]
    ranks, eligible = ranked_signals(bars, close.notna(), amount, signs)
    scores = np.stack([ranks[name].to_numpy(dtype=float) for name in names], axis=2)
    n = close.shape[1]
    ids = np.arange(n)
    settings = Settings(topk=n // 5, n_drop=1)
    # This next-open return is used only after decisions or once settled.
    returns = (opening.shift(-1) / opening - 1).to_numpy()

    def fields(i):
        return dict(
            can_buy=np.ones(n, bool), can_sell=np.ones(n, bool), mark_return=returns[i]
        )

    quarter = pd.Period("2024Q1")
    cutoff = quarter.start_time
    past = np.flatnonzero(
        (dates >= cutoff - pd.DateOffset(months=6)) & (dates < cutoff)
    )
    future = np.flatnonzero(dates.to_period("Q") == quarter)
    if not eligible.iloc[np.r_[past, future]].all().all():
        raise ValueError("This example expects all synthetic stocks to be eligible")
    history = [
        (dates[i], ids, scores[i], fields(i)) for i in past if dates[i + 1] < cutoff
    ]
    geometry = peer_geometry(scores[past], names)
    params = select_quarterly_repairs(history, geometry, names, settings, n)

    condition = CONDITIONS[choices[quarter]]
    feature, side = condition.split("_")
    x = cross_rank(characteristics(close, amount)[feature], eligible)
    single = (x > 0 if side == "high" else x < 0).to_numpy()
    multi = stock_tilt(close, amount, eligible, weights).to_numpy(dtype=float)
    account = Account(len(METHODS) * len(names), n, settings)
    first_targets, daily = [], []
    for i in future:
        variants = score_variants(scores[i], single[i], multi[i], geometry, *params)
        if not first_targets:
            for matrix in variants:
                order = np.argsort(-matrix[:, names.index("ROC5")], kind="stable")
                first_targets.append(" ".join(close.columns[order[: settings.topk]]))
        net = account.step(np.concatenate([s.T for s in variants]), ids, fields(i))
        daily.append(net.reshape(len(METHODS), len(names)).mean(axis=1))
    return first_targets, np.prod(1 + np.array(daily), axis=0) - 1


if __name__ == "__main__":
    targets, cumulative = demo()
    print("Synthetic stocks and returns, with fixed Nasdaq 100 gate inputs for 2024Q1")
    print(f"{'Policy':18} {'First ROC5 target list':26} {'41-factor net return':>22}")
    for method, target, value in zip(METHODS, targets, cumulative):
        print(f"{method:18} {target:26} {value:22.2%}")
