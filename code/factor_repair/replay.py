"""Quarterly replay of the six policies under a shared execution model."""

import numpy as np
import pandas as pd

from .execution import Account, Settings
from .gating import load_gates, stock_tilt
from .panel import FIELDS, load_panel, raw_close_amount
from .repairs import peer_geometry, peer_parts, select_quarterly_repairs

METHODS = (
    "original",
    "single_gate",
    "multiscale_gate",
    "tail_cap",
    "tail_fold",
    "peer_shrinkage",
)


def score_variants(a, single, multiscale, geometry, cap, fold, masks):
    """Return score matrices in METHODS order, one row per eligible stock."""
    if geometry is None:
        capped = folded = peer = a
    else:
        parts = peer_parts(a, geometry)
        peer = a + sum(parts[k] * ((masks >> k) & 1) for k in range(3))
        capped = np.minimum(a, cap)
        folded = a - 2 * np.maximum(a - fold, 0)
    return [
        a,
        a * (1 + 0.5 * single[:, None]),
        a * (1 + 0.5 * multiscale[:, None]),
        capped,
        folded,
        peer,
    ]


def prepare_days(frame, assets, names, signs, calendar, choices, tilt):
    """Apply signs once, after re-ranking the lagged panel on each eligible set."""
    days, ends, gates = {}, {}, {}
    for date, group in frame.groupby("date", sort=False):
        if date > calendar.index[-1]:
            break
        if (
            not (group.feature_date < date).all()
            or not (group.label_end > date).all()
            or group.label_end.nunique() != 1
        ):
            raise ValueError(f"Invalid timestamps on {date}")
        if not pd.Index(group.asset).equals(assets):
            raise ValueError(f"Incomplete valuation rows on {date}")
        ids = np.flatnonzero(group.eligible)
        ranks = group.iloc[ids][names].rank().to_numpy()
        if not np.isfinite(ranks).all():
            raise ValueError(f"Missing factor for an eligible asset on {date}")
        a = (
            (2 * (ranks - 1) / (len(ids) - 1) - 1) * signs
            if len(ids) > 1
            else np.zeros_like(ranks)
        )
        fields = {f: group[f].to_numpy() for f in FIELDS}
        if not np.isfinite(fields["mark_return"]).all():
            raise ValueError(f"Missing valuation return on {date}")
        days[date] = date, ids, a, fields
        ends[date] = group.label_end.iloc[0]
        if date in calendar.index:
            choice = choices.loc[date.to_period("Q")]
            single = np.zeros(len(ids))
            if choice != "original":
                feature, side, _ = choice.split("_")
                single = (
                    group[feature].to_numpy()[ids] * (1 if side == "high" else -1) > 0
                )
            gates[date] = single, tilt.loc[date].to_numpy(dtype=float)[ids]
    if not np.array_equal([ends.get(d) for d in calendar.index], calendar.to_numpy()):
        raise ValueError("Order/valuation calendar differs from the frozen evidence")
    return days, ends, gates


class Participation:
    """Table 17. Gross Multiscale orders relative to lagged traded value."""

    def __init__(self, n_factors):
        start = METHODS.index("multiscale_gate") * n_factors
        self.rows = slice(start, start + n_factors)
        self.orders = []

    def record(self, buy, sell, nav):
        # Equal factor weights, before netting opposite trades across factors.
        gross = (buy[self.rows] + sell[self.rows]) / nav[self.rows, None]
        self.orders.append(gross.mean(axis=0))

    def summarize(self, adv, market, currency):
        weight = np.stack(self.orders)
        volume = adv.to_numpy()
        valid = (weight > 1e-12) & np.isfinite(volume) & (volume > 0)
        w = weight[valid]
        if not w.size:
            raise ValueError(f"No orders with valid ADV for {market}")
        ratio = 100_000_000 * w / volume[valid]
        order = ratio.argsort()
        q95 = order[np.searchsorted(w[order].cumsum(), 0.95 * w.sum())]
        total = weight.sum()
        return dict(
            market=market,
            currency=currency,
            p95_pct=100 * ratio[q95],
            above_1pct_adv_pct=100 * w[ratio > 0.01].sum() / total,
            above_5pct_adv_pct=100 * w[ratio > 0.05].sum() / total,
            missing_adv_pct=100 * weight[~valid].sum() / total,
        )


def run_market(plan, market, folder, data_root):
    """Start from cash once. Carry holdings and cash across all quarters."""
    settings = Settings.from_plan(plan, market)
    names = [x["name"] for x in plan["factors"]]
    signs = np.array([x["direction"] for x in plan["factors"]])
    calendar, choices, weights = load_gates(folder, market, plan["markets"][market])
    frame = load_panel(data_root, market, names)
    assets = pd.Index(sorted(frame.asset.unique()))
    close, amount = raw_close_amount(data_root, plan, market, assets)
    if not calendar.index.isin(close.index).all():
        raise ValueError("Benchmark calendar is missing order dates")
    eligible = (
        frame.pivot(index="date", columns="asset", values="eligible")
        .reindex(index=close.index, columns=assets)
        .eq(True)
    )
    if (eligible.any() & ~close.notna().any()).any():
        raise ValueError("Source bars are missing for eligible stocks")
    window = calendar.loc["2022-07":"2026-04"].index
    adv = amount.rolling(20).mean().shift(1).loc[window]
    participation = Participation(len(names))
    tilt = stock_tilt(close, amount, eligible, weights)
    days, ends, gates = prepare_days(
        frame, assets, names, signs, calendar, choices, tilt
    )
    del frame, close, amount, tilt, eligible
    account = Account(len(METHODS) * len(names), len(assets), settings)
    records = []
    quarters = calendar.index.to_period("Q")
    for q in quarters.unique():
        cutoff = q.start_time
        lower = cutoff - pd.DateOffset(months=6)
        historical = [d for d in days if lower <= d < cutoff]
        settled = [days[d] for d in historical if ends[d] < cutoff]
        geometry = cap = fold = masks = None
        if market != "star50" or q >= pd.Period("2021Q2"):
            geometry = peer_geometry([days[d][2] for d in historical], names)
            cap, fold, masks = select_quarterly_repairs(
                settled, geometry, names, settings, len(assets)
            )
        for date in calendar.index[quarters == q]:
            _, ids, a, fields = days[date]
            scores = score_variants(a, *gates[date], geometry, cap, fold, masks)
            values = account.step(
                np.concatenate([s.T for s in scores]),
                ids,
                fields,
                observe=participation.record if date in window else None,
            )
            net = values.reshape(len(METHODS), len(names)).mean(axis=1)
            records.append([market, date, *net])
        print(market, q, flush=True)
    returns = pd.DataFrame(records, columns=["market", "order_date", *METHODS])
    currency = "USD" if plan["markets"][market]["country"] == "us" else "CNY"
    return returns, participation.summarize(adv, market, currency)
