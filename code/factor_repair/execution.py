"""Long-only factor accounts with opening-auction fills and a daily exit quota."""

from dataclasses import dataclass
from math import ceil

import numpy as np


@dataclass(frozen=True)
class Settings:
    topk: int
    n_drop: int
    buy_cost_bps: float = 5.0
    sell_cost_bps: float = 15.0

    @classmethod
    def from_plan(cls, plan, market):
        topk = ceil(plan["markets"][market]["size"] * plan["top_fraction"])
        quota = max(1, ceil(topk * plan["daily_drop_fraction_of_holdings"]))
        return cls(topk, quota, plan["buy_cost_bps"], plan["sell_cost_bps"])


class Account:
    """A row per factor × policy, a column per asset. All rows start in cash."""

    def __init__(self, count, assets, settings):
        self.holdings = np.zeros((count, assets))
        self.cash = np.ones(count)
        self.settings = settings

    def _target(self, scores, eligible, nav):
        """Apply the exit quota to informative rankings, then fill empty slots.

        Sort only eligible names. A removed constituent leaves the target
        immediately, with its sale still subject to the execution mask.
        """
        target = np.zeros_like(self.holdings)
        if len(eligible) < 2:
            return target
        k = self.settings.topk
        rows = np.arange(len(nav))[:, None]
        # The panel is asset-sorted, so stable ties use the asset identifier.
        order = eligible[np.argsort(-scores, axis=1, kind="stable")]
        keep = self.holdings[rows, order] > 1e-12
        # Count from the worst rank to identify the first n_drop exits.
        outside = keep[:, k:]
        outside &= np.cumsum(outside[:, ::-1], axis=1)[:, ::-1] > self.settings.n_drop
        slots = k - keep.sum(axis=1, keepdims=True)
        keep |= np.cumsum(~keep, axis=1) <= slots
        # The original executor liquidates flat or undefined rankings.
        keep &= np.std(scores, axis=1, keepdims=True) >= 1e-12
        target[rows, order] = keep * (nav[:, None] / k)
        return target

    def step(self, scores, eligible, fields, *, observe=None):
        """Trade at the open and return net returns through the next open."""
        nav = self.cash + self.holdings.sum(axis=1)
        if not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError("Invalid pre-trade net asset value")
        target = self._target(scores, eligible, nav)
        sell_fee = self.settings.sell_cost_bps / 10_000
        buy_fee = self.settings.buy_cost_bps / 10_000
        sell = np.maximum(self.holdings - target, 0.0)
        sell[:, ~fields["can_sell"]] = 0
        self.holdings -= sell
        self.cash += sell.sum(axis=1) * (1 - sell_fee)

        buy = np.maximum(target - self.holdings, 0.0)
        buy[:, ~fields["can_buy"]] = 0
        requested = buy.sum(axis=1)
        active = requested > 0
        scale = np.ones(len(nav))
        scale[active] = np.minimum(
            1.0,
            np.maximum(self.cash[active], 0.0) / (requested[active] * (1 + buy_fee)),
        )
        buy *= scale[:, None]
        self.holdings += buy
        self.cash -= buy.sum(axis=1) * (1 + buy_fee)
        if (self.cash < -1e-9).any():
            raise ValueError("Negative cash after trading")
        if observe is not None:
            observe(buy, sell, nav)
        self.holdings *= 1 + fields["mark_return"]
        return (self.cash + self.holdings.sum(axis=1)) / nav - 1
