"""Rebuild Tables 19–22 from the saved daily rank statistics by factor."""

import csv
from pathlib import Path
from statistics import fmean

_MARKETS = ("sp500", "nasdaq100", "csi300", "star50", "sse50", "csi1000")
_METHODS = ("tail_cap", "tail_fold", "peer_shrinkage")


def rank_tables(data: Path) -> dict[str, list[dict]]:
    """Return unrounded statistics in the paper's market and factor order.

    Each source row already averages daily Spearman correlations within one
    index and factor. Give each factor equal weight within its index. The
    change frequency uses valid dates for that factor as its denominator.
    """
    records = {}
    totals = dict.fromkeys(_METHODS, 0)
    with (data / "paper46/rank_preservation.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            method, market, factor = row["method"], row["market"], row["factor"]
            key = method, market, factor
            if (
                method not in _METHODS
                or market not in _MARKETS
                or not factor
                or key in records
            ):
                raise ValueError(f"Unexpected or duplicate rank record {key}")
            valid, changed = int(row["valid_days"]), int(row["changed_valid_days"])
            if not 0 < changed <= valid <= int(row["sessions"]):
                raise ValueError(f"Invalid rank coverage for {key}")
            rho, changed_rho = float(row["mean_rho"]), float(row["changed_mean_rho"])
            if not (-1 <= rho <= 1 and -1 <= changed_rho <= 1):
                raise ValueError(f"Invalid rank correlation for {key}")
            records[key] = rho, changed_rho, 100 * changed / valid
            totals[method] += valid

    # Every factor-index pair in the published archive has changed dates.
    factors = list(dict.fromkeys(factor for _, _, factor in records))
    if len(factors) != 41 or len(records) != len(_MARKETS) * len(_METHODS) * 41:
        raise ValueError("Expected all 41 factors for six indices and three repairs")
    if any(n != 231_148 for n in totals.values()):
        raise ValueError("Expected 231,148 valid factor-index-days per repair")

    by_market = []
    for market in _MARKETS:
        row = {"market": market}
        for method in _METHODS:
            observations = [records[method, market, f] for f in factors]
            for name, values in zip(
                ("mean_rho", "changed_mean_rho", "changed_pct"), zip(*observations)
            ):
                row[f"{method}_{name}"] = fmean(values)
        by_market.append(row)
    mean = {"market": "mean"}
    for column in by_market[0]:
        if column != "market":
            mean[column] = fmean(r[column] for r in by_market)
    tables = {"table19_rank_by_market": [*by_market, mean]}

    for number, method in enumerate(_METHODS, start=20):
        by_factor = []
        for factor in factors:
            row = {"factor": factor}
            for market in _MARKETS:
                row[market] = records[method, market, factor][0]
            row["changed_mean_rho"] = fmean(
                records[method, m, factor][1] for m in _MARKETS
            )
            by_factor.append(row)
        tables[f"table{number}_{method}_by_factor"] = by_factor
    return tables
