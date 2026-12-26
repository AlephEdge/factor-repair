"""Recompute the main paper estimates offline from the released account records."""
import argparse
import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import fmean

DATA = Path(__file__).resolve().parents[1] / "results"
MARKETS = {
    "sp500": "S&P 500",
    "nasdaq100": "Nasdaq 100",
    "csi300": "CSI 300",
    "star50": "STAR 50",
    "sse50": "SSE 50",
    "csi1000": "CSI 1000",
}
METHODS = {
    "original": "Original",
    "single_gate": "Single",
    "multiscale_gate": "Multiscale",
    "tail_cap": "Cap",
    "tail_fold": "Fold",
    "peer_shrinkage": "Peer",
}
REPAIRS = tuple(METHODS)[1:]
MONTHS = [
    f"{y}-{m:02}"
    for y in range(2022, 2027)
    for m in range(1, 13)
    if (2022, 7) <= (y, m) <= (2026, 4)
]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def values(rows, field):
    return [float(row[field]) for row in rows]


def averages(rows, fields):
    return {key: fmean(values(rows, key)) for key in fields}


def check_dates(rows, key, first, last, count, market):
    dates = [date.fromisoformat(row[key]) for row in rows]
    require(
        len(dates) == count
        and dates[0].isoformat() == first
        and dates[-1].isoformat() == last
        and all(a < b for a, b in zip(dates, dates[1:])),
        f"Unexpected {key} calendar for {market}",
    )


def cumulative(daily):
    """Compound the already averaged daily net returns, expressed as fractions."""
    return {
        key: 100 * (math.prod(1 + r for r in values(daily, key)) - 1) for key in METHODS
    }


def order_months(nav):
    """NAV at the next local open settles today's order, even across months."""
    endpoints = {}
    for order, settlement in zip(nav, nav[1:]):
        month = order["valuation_open"][:7]
        start = endpoints[month][0] if month in endpoints else order
        endpoints[month] = (start, settlement)
    # Daily gross returns telescope between the opening and closing valuations.
    return {
        month: {key: 100 * (float(b[key]) / float(a[key]) - 1) for key in METHODS}
        for month, (a, b) in endpoints.items()
    }


def accounts(data):
    navs = defaultdict(list)
    for row in read_csv(data / "paper46/comparison_nav.csv"):
        navs[row["market"]].append(row)
    require(navs.keys() == MARKETS.keys(), "Unexpected markets in comparison_nav.csv")
    full, monthly, gaps = [], {}, []
    for market, nav in navs.items():
        daily = read_csv(data / "full_period" / f"{market}.csv")
        us, star = market in ("sp500", "nasdaq100"), market == "star50"
        check_dates(
            daily,
            "order_date",
            "2020-07-24" if star else "2020-01-02",
            "2026-05-28",
            1609 if us else (1415 if star else 1549),
            market,
        )
        check_dates(
            nav,
            "valuation_open",
            "2022-07-01",
            "2026-05-01" if us else "2026-05-06",
            962 if us else 930,
            market,
        )
        for key in METHODS:
            require(
                all(math.isfinite(r) and r > -1 for r in values(daily, key)),
                f"Invalid daily return for {market} {key}",
            )
            require(
                float(nav[0][key]) == 1
                and all(math.isfinite(n) and n > 0 for n in values(nav, key)),
                f"Invalid opening valuation for {market} {key}",
            )
        full.append(dict(market=market, **cumulative(daily)))
        monthly[market] = order_months(nav)
        require(
            list(monthly[market]) == MONTHS, f"Unexpected order months for {market}"
        )

        # Preserve both archived runs. Quantify their difference on matching dates.
        subset = [
            row for row in daily if MONTHS[0] <= row["order_date"][:7] <= MONTHS[-1]
        ]
        require(
            [r["order_date"] for r in subset]
            == [r["valuation_open"] for r in nav[:-1]],
            f"Order dates disagree between archives for {market}",
        )
        sliced = cumulative(subset)
        for key in METHODS:
            window = 100 * (float(nav[-1][key]) - 1)
            gaps.append(
                dict(
                    market=market,
                    method=key,
                    paper46_pct=window,
                    full_slice_pct=sliced[key],
                    difference_pp=window - sliced[key],
                )
            )
    full.append(dict(market="mean", **averages(full, METHODS)))
    monthly["mean"] = {
        m: averages([monthly[k][m] for k in MARKETS], METHODS) for m in MONTHS
    }
    return full, monthly, gaps


def paired(monthly):
    contrasts = [(k, "original") for k in REPAIRS] + [
        ("multiscale_gate", "single_gate")
    ]
    for market, months in monthly.items():
        for method, baseline in contrasts:
            gains = [r[method] - r[baseline] for r in months.values()]
            ahead = sum(
                x > 1e-8 for x in gains
            )  # percentage-point tolerance in the paper
            yield dict(
                market=market,
                method=method,
                baseline=baseline,
                mean_pp=fmean(gains),
                months_ahead=ahead,
                months=len(gains),
                win_pct=100 * ahead / len(gains),
            )


def sensitivity(monthly):
    def summarize(exclusion, observations):
        means = averages(observations, ("original", "single_gate", "multiscale_gate"))
        multi, single, base = (
            means["multiscale_gate"],
            means["single_gate"],
            means["original"],
        )
        return dict(
            omitted=exclusion,
            months=len(observations),
            multiscale_minus_original_pp=multi - base,
            single_minus_original_pp=single - base,
            multiscale_minus_single_pp=multi - single,
        )

    for label in ["2026-04", "2022", "2023", "2024", "2025", "2026"]:
        yield summarize(
            label, [r for m, r in monthly["mean"].items() if not m.startswith(label)]
        )
    for label in MARKETS:
        remaining = [k for k in MARKETS if k != label]
        yield summarize(
            label,
            [averages([monthly[k][m] for k in remaining], METHODS) for m in MONTHS],
        )


def rank_metrics(data):
    """The two gating rules and three other repairs have different source summaries."""
    strength, ranks = [], []
    grouped = defaultdict(list)
    for row in read_csv(data / "paper46/strength_summary.csv"):
        grouped[row["method"], float(row["strength"])].append(row)
    fields = (
        "net_return_pct",
        "mean_spearman",
        "target_overlap_pct",
        "held_overlap_pct",
    )
    for (code, scale), rows in grouped.items():
        require(
            len(rows) == 6 and {r["market"] for r in rows} == MARKETS.keys(),
            f"Incomplete strength records for {code} at {scale}",
        )
        key = {"A": "original", "B": "single_gate", "M6_q": "multiscale_gate"}[code]
        strength.append(dict(method=key, strength=scale, **averages(rows, fields)))
        if scale == 0.5:
            for row in rows:
                ranks.append(
                    dict(
                        market=row["market"],
                        method=key,
                        mean_rho=float(row["mean_spearman"]),
                    )
                )

    saved = read_csv(data / "paper46/rank_preservation.csv")
    for key in ("tail_cap", "tail_fold", "peer_shrinkage"):
        records = [r for r in saved if r["method"] == key]
        require(
            sum(int(r["valid_days"]) for r in records) == 231148,
            f"Unexpected coverage for {key}",
        )
        for market in MARKETS:
            rows = [r for r in records if r["market"] == market]
            require(
                len(rows) == len({r["factor"] for r in rows}) == 41,
                f"Expected 41 factors for {market} {key}",
            )
            ranks.append(
                dict(
                    market=market, method=key, mean_rho=fmean(values(rows, "mean_rho"))
                )
            )
    for key in REPAIRS:
        series = [r["mean_rho"] for r in ranks if r["method"] == key]
        require(len(series) == 6, f"Incomplete rank summaries for {key}")
        ranks.append(dict(market="mean", method=key, mean_rho=fmean(series)))
    return strength, ranks


def verify(data, tables):
    expected = read_csv(data / "full_period_table.csv")
    full = {r["market"]: r for r in tables["full_period"]}
    require(
        len(expected) == len(full) and {r["market"] for r in expected} == full.keys(),
        "Missing full-period comparisons",
    )
    for row in expected:
        market = row["market"]
        for key in METHODS:
            require(
                round(full[market][key], 2) == float(row[key]),
                f"Full-period table mismatch for {market} {key}",
            )

    by_name = {**MARKETS, "mean": "Mean"}
    pairs = {
        (by_name[r["market"]], METHODS[r["method"]]): r
        for r in tables["paired"]
        if r["baseline"] == "original"
    }
    intervals = read_csv(data / "paper46/monthly_intervals.csv")
    for block in ("3", "6"):
        rows = [r for r in intervals if r["block_months"] == block]
        require(
            len(rows) == len(pairs)
            and {(r["market"], r["method"]) for r in rows} == pairs.keys(),
            f"Incomplete monthly comparisons for block length {block}",
        )
        for row in rows:
            key = (row["market"], row["method"])
            r = pairs[key]
            require(
                abs(r["mean_pp"] - float(row["mean_pp"])) < 5.1e-10
                and r["months_ahead"] == int(row["months_ahead"]),
                f"Monthly comparison mismatch for {key}",
            )

    reported = dict(zip(REPAIRS, (0.981, 0.976, 0.997, 0.957, 0.975)))
    for r in tables["rank_summary"]:
        if r["market"] == "mean":
            require(
                round(r["mean_rho"], 3) == reported[r["method"]],
                "Rank correlation mismatch",
            )
    strength = {(r["method"], r["strength"]): r for r in tables["strength_summary"]}
    refs = read_csv(data / "paper46/strength.csv")
    require(len(strength) == 21 and len(refs) == 11, "Incomplete strength experiment")
    for row in refs:
        scale = float(row["strength"])
        for label in ("single", "multiscale"):
            r = strength[(label + "_gate" if scale else "original", scale)]
            require(
                abs(r["net_return_pct"] - float(row[label + "_return_pct"])) < 5.1e-9
                and abs(r["mean_spearman"] - float(row[label + "_rho"])) < 5.1e-9,
                f"Strength mismatch for {label} at {scale}",
            )
    gate = strength["multiscale_gate", 0.5]
    require(
        round(gate["target_overlap_pct"]) == 84
        and round(gate["held_overlap_pct"]) == 51,
        "Overlap mismatch at strength 0.5",
    )


def reproduce(data=DATA):
    full, monthly, gaps = accounts(data)
    strength, ranks = rank_metrics(data)
    tables = {
        "full_period": full,
        "monthly_returns": [
            dict(market=k, order_month=m, **r)
            for k, months in monthly.items()
            for m, r in months.items()
        ],
        "paired": list(paired(monthly)),
        "sensitivity": list(sensitivity(monthly)),
        "rank_summary": ranks,
        "strength_summary": strength,
        "archive_difference": gaps,
    }
    verify(data, tables)
    return tables


def export(tables, output):
    output = output.resolve()
    require(
        not output.is_relative_to(DATA.resolve()),
        "Choose an output directory outside results/",
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Write recalculated CSVs to this directory"
    )
    args = parser.parse_args()
    tables = reproduce()
    print("Full-period cumulative net returns (%)")
    print(f"{'Market':12}" + "".join(f"{name:>12}" for name in METHODS.values()))
    for r in tables["full_period"]:
        print(
            f"{MARKETS.get(r['market'], 'Mean'):12}"
            + "".join(f"{r[k]:12.2f}" for k in METHODS)
        )
    print("\nJuly 2022 to April 2026, equal-market monthly gains over Original")
    print(f"{'Method':12}{'Gain (pp)':>12}{'Ahead':>10}{'Win (%)':>10}{'Rank rho':>12}")
    rho = {
        r["method"]: r["mean_rho"]
        for r in tables["rank_summary"]
        if r["market"] == "mean"
    }
    for r in tables["paired"]:
        if r["market"] == "mean" and r["baseline"] == "original":
            k = r["method"]
            print(
                f"{METHODS[k]:12}{r['mean_pp']:+12.3f}{r['months_ahead']:7}/46"
                f"{r['win_pct']:10.1f}{rho[k]:12.3f}"
            )
    print(
        "\nChecks passed. The two periods use separate archived runs (see results/README.md)."
    )
    if args.output:
        export(tables, args.output)
        print(f"Saved {len(tables)} tables to {args.output}")


if __name__ == "__main__":
    main()
