"""Tables 8–13 from archived portfolio returns and matched shadow spreads.

Resample all indices together and check the intervals against the archive.
"""

import csv
from itertools import groupby
from math import prod
from statistics import fmean, pstdev


MARKETS = ("sp500", "nasdaq100", "csi300", "star50", "sse50", "csi1000")
MONTHS = [f"{2022 + n // 12}-{1 + n % 12:02}" for n in range(6, 52)]
QUARTERS = [f"{2021 + n // 4}Q{1 + n % 4}" for n in range(3, 21)]
INPUTS = ("liq5", "liq20", "liq60", "vol5", "vol20", "vol60")
WINDOWS = (5, 21, 63, 126, 252)

# B = Single, M2 = 20-day continuous gate, M6 = Multiscale. The _G
# portfolios match Multiscale's coefficient budget each quarter.
CONTROLS = {
    "M6_minus_M2_native": ("M6_q", "M2_q"),
    "M6_minus_M2_matched_G": ("M6_q", "M2_q_G"),
    "M6_minus_M2_fixed_L1": None,  # The archive contains the paired gap in pp.
    "M6_dynamic_L1_minus_M2_dynamic_L1": ("M6_dynamic_L1", "M2_dynamic_L1"),
    "M6_dynamic_minus_static_L1": ("M6_dynamic_L1", "M6_static_L1"),
    "M2_dynamic_minus_static_L1": ("M2_dynamic_L1", "M2_static_L1"),
}
TIMING = {
    f"{rule}_minus_{base}": (rule, base)
    for rule, base in (
        ("B_1Q", "B"),
        ("B_4Q", "B"),
        ("B_settlement_2Q", "B"),
        ("M6_semiannual", "M6_q"),
        ("M6_full_2018", "M6_q"),
        ("M6_full_2019", "M6_q"),
        ("M6_zero_2019", "M6_q"),
        ("lookback63_q", "M6_q"),
        ("lookback252_q", "M6_q"),
        ("observed_only_q", "M6_q"),
        ("M6_full_2019", "M6_full_2018"),
    )
}


def _read(path, *keys):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row.pop(field) for field in keys)
            if key in rows:
                raise ValueError(f"Duplicate key {key} in {path.name}")
            rows[key] = {name: float(v) for name, v in row.items() if v}
    return rows


def _load(data):
    folder = data / "controls"
    monthly = _read(folder / "monthly_controls.csv", "market", "month")
    spreads = _read(folder / "quarterly_spreads.csv", "quarter", "market", "input")
    intervals = _read(folder / "intervals.csv", "table", "comparison", "block_length")
    if len(monthly) != 276 or len(spreads) != 648 or len(intervals) != 29:
        raise ValueError("Unexpected number of observations in the control files")
    return monthly, spreads, intervals


def _decompose(r, suffix):
    """Average the two orders in which the 5- and 60-day inputs can enter."""
    base, short, long = (r[k + suffix] for k in ("M2_q", "W5_20", "W20_60"))
    short_gain = (short - base + r["M6_q"] - long) / 2
    long_gain = (long - base + r["M6_q"] - short) / 2
    return short_gain, long_gain


def _market_tables(monthly):
    decomposition, windows, reset = [], [], []
    paths = {}
    for market in MARKETS:
        rows = [monthly[market, month] for month in MONTHS]
        own = [_decompose(r, "") for r in rows]
        matched = [_decompose(r, "_G") for r in rows]
        decomposition.append(
            dict(
                market=market,
                days20_minus_single_pp=100 * fmean(r["M2_q"] - r["B"] for r in rows),
                phi5_pp=100 * fmean(x for x, _ in own),
                phi60_pp=100 * fmean(y for _, y in own),
            )
        )
        windows.append(
            dict(
                market=market,
                own_5_bp=10000 * fmean(x for x, _ in own),
                own_60_bp=10000 * fmean(y for _, y in own),
                matched_5_bp=10000 * fmean(x for x, _ in matched),
                matched_60_bp=10000 * fmean(y for _, y in matched),
            )
        )
        # 15 complete quarters. The 46th month, April 2026, starts a new one.
        paths[market] = []
        for start in range(0, 45, 3):
            q = rows[start : start + 3]
            single, branch, continuous = (
                prod(1 + r[key] for r in q) for key in ("B", "branch_M6_q", "M6_q")
            )
            paths[market].append((100 * (branch - single), 100 * (continuous - single)))
    for table in (decomposition, windows):
        table.append(
            dict(
                market="mean",
                **{k: fmean(r[k] for r in table) for k in table[0] if k != "market"},
            )
        )
    # A win in the mean row is a positive concurrent six-index mean.
    paths["mean"] = [tuple(map(fmean, zip(*values))) for values in zip(*paths.values())]
    for market, series in paths.items():
        branch, continuous = zip(*series)
        reset.append(
            dict(
                market=market,
                reset_pp=fmean(branch),
                continuous_pp=fmean(continuous),
                reset_win_pct=100 * fmean(v > 0 for v in branch),
            )
        )
    return decomposition, windows, reset


def _paired(monthly, contrasts):
    """Concurrent six-index monthly differences in percentage points."""
    rows = [
        {k: fmean(monthly[m, t][k] for m in MARKETS) for k in monthly[MARKETS[0], t]}
        for t in MONTHS
    ]
    return {
        name: [
            100 * (r[pair[0]] - r[pair[1]]) if pair else r[name + "_pp"] for r in rows
        ]
        for name, pair in contrasts.items()
    }


def _ranks(values):
    """Normalize pooled midranks to mean zero and population variance one."""
    ranks = [0.0] * len(values)
    start = 0
    for _, indices in groupby(
        sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__
    ):
        group = list(indices)
        for i in group:
            ranks[i] = start + (len(group) + 1) / 2
        start += len(group)
    center = (len(ranks) + 1) / 2
    scale = pstdev(ranks)
    return [(x - center) / scale for x in ranks]


def _persistence(spreads, intervals):
    def pooled_ranks(dim, key):
        values = []
        for market in MARKETS:
            series = [spreads[q, market, dim][key] for q in QUARTERS]
            mean, scale = fmean(series), pstdev(series)
            values.extend((v - mean) / scale for v in series)
        return _ranks(values)

    result = []
    for dim in INPUTS:
        future = pooled_ranks(dim, "future_63")
        row = {"input": dim}
        for w in WINDOWS:
            past = pooled_ranks(dim, f"past_{w}")
            row[f"rho_{w}"] = fmean(a * b for a, b in zip(past, future))
        for block in ("1", "2"):
            bounds = intervals["13", dim, block]
            row[f"rho_126_block{block}_low"] = bounds["point_low"]
            row[f"rho_126_block{block}_high"] = bounds["point_high"]
        result.append(row)
    return result


def control_tables(data):
    """Build the six tables from the controls directory under data."""
    monthly, spreads, reference = _load(data)
    intervals = _bootstrap(monthly, spreads, reference)
    decomposition, windows, reset = _market_tables(monthly)

    labels = {
        "10": [
            "Extra windows, own budgets",
            "Extra windows, matched budgets",
            "Multiscale minus 20-day rule with unit budget",
            "Extra windows, unit budgets and same starting holdings",
            "Quarterly vs. fixed, six inputs",
            "Quarterly vs. fixed, two inputs",
        ],
        "12": [
            "One quarter of returns vs. Single",
            "Four quarters of returns vs. Single",
            "Two settlement quarters vs. Single",
            "January/July coefficient updates vs. Multiscale",
            "All settlements, 2018 shadows vs. Multiscale",
            "All settlements, 2019 shadows vs. Multiscale",
            "Zero fill, 2019 shadows vs. Multiscale",
            "63-session mean vs. Multiscale",
            "252-session mean with fallback vs. Multiscale",
            "Observed spreads only vs. Multiscale",
            "2019 vs. 2018, all settlements",
        ],
    }

    def paired_rows(table, contrasts):
        return [
            dict(comparison=label, mean_pp=fmean(series), **intervals[table, name, "3"])
            for label, (name, series) in zip(
                labels[table], _paired(monthly, contrasts).items(), strict=True
            )
        ]

    return {
        "table08_decomposition": decomposition,
        "table09_windows": windows,
        "table10_controls": paired_rows("10", CONTROLS),
        "table11_holdings": reset,
        "table12_timing": paired_rows("12", TIMING),
        "table13_persistence": _persistence(spreads, intervals),
    }


def _bootstrap(monthly, spreads, archive):
    """Check all 35 archived confidence intervals against the seeded bootstrap."""
    import numpy as np

    intervals = {}

    def indices(rng, n, block, count):
        starts = rng.integers(0, n, size=(count, (n + block - 1) // block))
        return ((starts[:, :, None] + np.arange(block)) % n).reshape(count, -1)[:, :n]

    def check(draws, table, keys, block, family=1):
        reference = [archive[table, key, str(block)] for key in keys]
        tail = 0.025 / family
        prefix = "adjusted" if family > 1 else "point"
        target = [[r[prefix + "_low"], r[prefix + "_high"]] for r in reference]
        bounds = np.quantile(draws, [tail, 1 - tail], axis=0).T
        np.testing.assert_allclose(bounds, target, rtol=0, atol=1e-10)
        for key, (lo, hi) in zip(keys, bounds):
            pair = intervals.setdefault((table, key, str(block)), {})
            pair[prefix + "_low"], pair[prefix + "_high"] = lo, hi

    # The return contrasts are linear, so markets can be averaged before
    # taking the same time-index sample across all markets and policies.
    for table, spec, seed in (("10", CONTROLS, 2026112206), ("12", TIMING, 20261125)):
        values = np.column_stack(list(_paired(monthly, spec).values()))
        rng = np.random.default_rng(seed)
        draws = np.concatenate(
            [values[indices(rng, 46, 3, 1000)].mean(axis=1) for _ in range(50)]
        )
        check(draws, table, spec, 3)
        if table == "10":
            check(draws, table, spec, 3, family=6)

    def standardized_ranks(values):
        # Draw × quarter × market × input. Resampling induces exact ties.
        z = (values - values.mean(axis=1, keepdims=True)) / np.maximum(
            values.std(axis=1, keepdims=True), 1e-30
        )
        z = z.reshape(len(z), -1, len(INPUTS))
        order = z.argsort(axis=1)
        ordered = np.take_along_axis(z, order, axis=1)
        pos = np.arange(z.shape[1])[None, :, None]
        starts = np.diff(ordered, axis=1, prepend=-np.inf) != 0
        ends = np.diff(ordered, axis=1, append=np.inf) != 0
        first = np.maximum.accumulate(np.where(starts, pos, 0), axis=1)
        candidate = np.where(ends, pos, z.shape[1])
        last = np.minimum.accumulate(candidate[:, ::-1], axis=1)[:, ::-1]
        ranks = np.empty_like(z)
        np.put_along_axis(ranks, order, (first + last) / 2, axis=1)
        return ranks - ranks.mean(axis=1, keepdims=True)

    past, future = [
        np.array(
            [
                [[spreads[q, m, d][key] for d in INPUTS] for m in MARKETS]
                for q in QUARTERS
            ]
        )
        for key in ("past_126", "future_63")
    ]
    for block in (1, 2):
        rng = np.random.default_rng(20261222 + block)
        draws = []
        for start in range(0, 10000, 128):
            count = min(128, 10000 - start)
            ix = indices(rng, 18, block, count)
            # The original study interleaved a separate null sample each batch.
            indices(rng, 18, block, count)
            a, b = standardized_ranks(past[ix]), standardized_ranks(future[ix])
            draws.append(
                (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
            )
        check(np.concatenate(draws), "13", INPUTS, block)
    return intervals
