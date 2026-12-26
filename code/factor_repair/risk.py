"""Tables 14–18 for the 46 order months from July 2022 through April 2026.

The daily account archive contains decimal net returns, turnover and fees.
Benchmark returns are compounded by order month. The ADV statistics and
stale fractions come from the execution audit at the security level.
"""

import csv
from itertools import accumulate, groupby
from math import fsum, isfinite, prod, sqrt
from operator import mul
from pathlib import Path
from statistics import fmean, linear_regression, stdev

_MARKETS = ("sp500", "nasdaq100", "csi300", "star50", "sse50", "csi1000")
_METHODS = ("original", "single_gate", "multiscale_gate")


def _read(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {row["market"] for row in rows} != set(_MARKETS):
        raise ValueError(f"Unexpected market coverage in {name}")
    return rows


def _intercept_hac(x, y):
    """OLS intercept and a three-lag Bartlett HAC interval, in percentage points."""
    beta, alpha = linear_regression(x, y)
    n, mean = len(x), fmean(x)
    ss = fsum((v - mean) ** 2 for v in x)
    # First row of (X'X)^-1 X' times the residuals, one term per month.
    z = [
        (1 / n - mean * (v - mean) / ss) * (r - alpha - beta * v) for v, r in zip(x, y)
    ]
    variance = fsum(t * t for t in z)
    for lag in (1, 2, 3):
        variance += 2 * (1 - lag / 4) * fsum(a * b for a, b in zip(z[lag:], z))
    half = 1.96 * sqrt(variance * n / (n - 2))
    return dict(intercept_pp=alpha, hac_low_pp=alpha - half, hac_high_pp=alpha + half)


def risk_tables(data: Path) -> dict[str, list[dict]]:
    """Recompute Tables 14–16, export archived Table 17 and reprice Table 18."""
    folder = data / "risk"
    daily = _read(folder, "daily_accounts")
    index = _read(folder, "benchmark_monthly")
    stale = _read(folder, "terminal_stale")
    capacity = _read(folder, "capacity")
    for rows in (stale, capacity):
        if tuple(row["market"] for row in rows) != _MARKETS:
            raise ValueError("Expected one execution audit per market in paper order")

    risk, benchmark, valuation = [], [], []
    stress = {bp: {key: [] for key in _METHODS} for bp in (0, 5, 10, 20)}
    for audit in stale:
        market = audit["market"]
        rows = [row for row in daily if row["market"] == market]
        dates = [row["order_date"] for row in rows]
        expected = 961 if market in ("sp500", "nasdaq100") else 929
        if len(rows) != expected or dates != sorted(set(dates)):
            raise ValueError(f"Invalid order calendar for {market}")
        months = [key for key, _ in groupby(date[:7] for date in dates)]
        ref = [row for row in index if row["market"] == market]
        if len(months) != 46 or months != [row["order_month"] for row in ref]:
            raise ValueError(f"Index and account months disagree for {market}")
        x = [100 * float(row["benchmark_return"]) for row in ref]
        exposure = {"market": market}
        terminal = {"market": market}
        monthly, wealth, adjusted = {}, {}, {}

        for key in _METHODS:
            net = [float(row[f"{key}_net_return"]) for row in rows]
            turnover = [float(row[f"{key}_turnover"]) for row in rows]
            fees = [float(row[f"{key}_cost"]) for row in rows]
            if not all(isfinite(v) for v in net + turnover + fees) or min(net) <= -1:
                raise ValueError(f"Invalid account data for {market} {key}")
            nav = list(accumulate((1 + r for r in net), mul, initial=1.0))
            wealth[key] = nav[-1]
            depth = max(
                1 - value / peak for value, peak in zip(nav, accumulate(nav, max))
            )
            risk.append(
                dict(
                    market=market,
                    method=key,
                    cumulative_net_pct=100 * (nav[-1] - 1),
                    annual_vol_pct=100 * sqrt(252) * stdev(net),
                    drawdown_pct=100 * depth,
                    turnover_pct=100 * fmean(turnover),
                    daily_fee_bp=10_000 * fmean(fees),
                )
            )

            # Apply extra charges to each day's observed two-sided turnover.
            for bp, returns in stress.items():
                end = prod(1 + (r - bp / 10_000 * t) for r, t in zip(net, turnover))
                returns[key].append(100 * (end - 1))

            groups = groupby(zip(dates, net), key=lambda pair: pair[0][:7])
            monthly[key] = [
                100 * (prod(1 + r for _, r in group) - 1) for _, group in groups
            ]
            exposure[f"{key}_beta"] = linear_regression(x, monthly[key]).slope
            fraction = float(audit[key])
            if not 0 <= fraction <= 1:
                raise ValueError(f"Invalid stale fraction for {market} {key}")
            terminal[f"{key}_stale_pct"] = 100 * fraction
            adjusted[key] = nav[-1] * (1 - fraction)

        gap = [m - a for m, a in zip(monthly["multiscale_gate"], monthly["original"])]
        benchmark.append({**exposure, **_intercept_hac(x, gap)})
        terminal["as_valued_pp"] = 100 * (
            wealth["multiscale_gate"] - wealth["original"]
        )
        terminal["full_write_down_pp"] = 100 * (
            adjusted["multiscale_gate"] - adjusted["original"]
        )
        valuation.append(terminal)

    # Gross Multiscale orders at 100 million local currency units. Security
    # orders and ADV observations are unavailable in this aggregate archive.
    for row in capacity:
        for key in row:
            if key.endswith("_pct"):
                row[key] = float(row[key])
                if not 0 <= row[key] <= 100:
                    raise ValueError(f"Invalid capacity statistic for {row['market']}")
    return {
        "table14_risk_cost": risk,
        "table15_cost_stress": [
            {
                "extra_bp": bp,
                **{f"{key}_pct": fmean(values) for key, values in returns.items()},
            }
            for bp, returns in stress.items()
        ],
        "table16_benchmark": benchmark,
        "table17_capacity": capacity,
        "table18_stale": valuation,
    }
