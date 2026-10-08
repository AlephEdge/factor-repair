#!/usr/bin/env python3
"""Causal replay of transparent market-specific repair-operation policies.

The experiment separates two decisions that the earlier selector mixed:

1. choose an operation family for the current market and quarter;
2. apply that one simple external repair to each original factor.

China follows the recent repair evidence; the US conditions that evidence on
the previous quarter's broad market direction.  Both rules use completed
quarters only and choose no repair when the best historical mean is not
positive.  These are development rules, not fresh external confirmation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from factor_repair.config import Config  # noqa: E402
from factor_repair.data import Panel  # noqa: E402
from factor_repair.research_data import load_research_panel  # noqa: E402
from scripts.analysis.evaluate_online_policy_portfolio import (  # noqa: E402
    canonical_expression,
    configuration as china_configuration,
    continuous_accounts,
    directions as china_directions,
)
from scripts.analysis.evaluate_us_external import frozen_directions  # noqa: E402


OUTPUT = ROOT / "runs" / "market_specific_operations"
CANDIDATES = [
    "liquidity_high_soft",
    "liquidity_low_soft",
    "volatility_high_soft",
    "volatility_low_soft",
]
CHINA_TRAILING_QUARTERS = 2
US_MIN_DIRECTION_MATCHES = 3


def compound(values: pd.Series | np.ndarray) -> float:
    return float(np.prod(1 + np.asarray(values, float)) - 1)


def candidate_history(country: str) -> pd.DataFrame:
    if country == "china":
        parts = []
        for market in ("csi300", "csi500"):
            path = ROOT / "plots" / "multiround_repair" / "diagnostics" / (
                f"{market}_repair_candidate_panel_conditions.csv"
            )
            parts.append(pd.read_csv(path).assign(market=market))
        result = pd.concat(parts, ignore_index=True)
    else:
        result = pd.read_csv(
            ROOT / "runs" / "external_us_stress" / "candidate_shadow_quarterly.csv"
        )
    result = result[result.candidate.isin(CANDIDATES)].copy()
    # The two universes in each country overlap.  A calendar quarter therefore
    # contributes once rather than masquerading as two independent samples.
    return result.groupby(
        ["quarter", "factor", "candidate"], as_index=False
    ).test_gain.mean()


def raw_market_state(data_root: Path, markets: list[str],
                     first_year: int, last_year: int) -> pd.DataFrame:
    rows = []
    for market in markets:
        yearly = []
        for year in range(first_year, last_year + 1):
            path = data_root / market / f"panel-{year}.parquet"
            if not path.exists():
                continue
            frame = pd.read_parquet(path, columns=[
                "date", "asset", "eligible", "benchmark_return", "label_end",
            ])
            yearly.append(frame[frame.eligible].copy())
        frame = pd.concat(yearly, ignore_index=True)
        frame["date"] = pd.to_datetime(frame.date)
        frame["label_end"] = pd.to_datetime(frame.label_end)
        frame["quarter"] = frame.date.dt.to_period("Q").astype(str)
        daily = frame.groupby(["quarter", "date"], as_index=False).agg(
            label_end=("label_end", "max"),
            benchmark_return=("benchmark_return", "median"),
        )
        for quarter, values in daily.groupby("quarter"):
            values = values.sort_values("date")
            # A row dated on the last session of a quarter earns its
            # mark-to-next-open return only at the next quarter's first open.
            # The new repair is also deployed at that open, so that return is
            # not available to the decision.  Outcome-derived state features
            # therefore use only rows whose label has settled by quarter-end.
            quarter_end = pd.Period(quarter, freq="Q").end_time.normalize()
            settled = values[values.label_end <= quarter_end]
            if len(settled) < 2:
                raise ValueError(
                    f"Insufficient settled state observations for {market}/{quarter}"
                )
            returns = settled.benchmark_return.fillna(0).to_numpy(float)
            rows.append({
                "market": market,
                "state_quarter": quarter,
                "quarter_return": compound(returns),
            })
    state = pd.DataFrame(rows).groupby("state_quarter", as_index=False)[
        ["quarter_return"]
    ].mean()
    state["quarter"] = (
        pd.PeriodIndex(state.state_quarter, freq="Q") + 1
    ).astype(str)
    return state


def candidate_gain_table(history: pd.DataFrame) -> pd.DataFrame:
    """One row per quarter and one realized mean gain per repair operation."""
    return history.groupby(
        ["quarter", "candidate"], as_index=False
    ).test_gain.mean().pivot(
        index="quarter", columns="candidate", values="test_gain"
    ).sort_index()


def _decision(quarter: str, scores: pd.Series, realized: pd.Series,
              rule: str, evidence_quarters: list[str],
              market_direction: str = "not_used") -> dict:
    best = str(scores.idxmax())
    selected = best if float(scores[best]) > 0 else "original"
    return {
        "quarter": quarter,
        "candidate": selected,
        "predicted_gain": float(scores.max()),
        "realized_mean_gain": (
            0.0 if selected == "original" else float(realized[selected])
        ),
        "history_quarters": len(evidence_quarters),
        "selection_rule": rule,
        "market_direction": market_direction,
        "evidence_quarters": "|".join(evidence_quarters),
    }


def fit_recent_mean_policy(history: pd.DataFrame, evaluation_start: str,
                           window: int = CHINA_TRAILING_QUARTERS) -> pd.DataFrame:
    """Choose the best positive operation over the latest completed quarters."""
    table = candidate_gain_table(history)
    decisions = []
    for quarter in table.index[table.index >= evaluation_start]:
        recent = table.loc[table.index < quarter].tail(window)
        if len(recent) != window:
            raise ValueError(f"{quarter} has only {len(recent)} prior quarters")
        decisions.append(_decision(
            quarter, recent[CANDIDATES].mean(), table.loc[quarter],
            f"trailing_{window}_quarter_mean", list(recent.index),
        ))
    return pd.DataFrame(decisions)


def fit_direction_policy(history: pd.DataFrame, state: pd.DataFrame,
                         evaluation_start: str,
                         min_matches: int = US_MIN_DIRECTION_MATCHES) -> pd.DataFrame:
    """Choose from past quarters with the same prior-quarter market direction."""
    table = candidate_gain_table(history).reset_index().merge(
        state[["quarter", "quarter_return"]], on="quarter", validate="one_to_one"
    ).sort_values("quarter").set_index("quarter")
    decisions = []
    for quarter in table.index[table.index >= evaluation_start]:
        past = table.loc[table.index < quarter]
        direction_up = bool(table.loc[quarter, "quarter_return"] >= 0)
        matched = past[(past.quarter_return >= 0) == direction_up]
        fallback = len(matched) < min_matches
        evidence = past if fallback else matched
        rule = "same_direction_mean_fallback_all" if fallback else "same_direction_mean"
        decisions.append(_decision(
            quarter, evidence[CANDIDATES].mean(), table.loc[quarter], rule,
            list(evidence.index), "up" if direction_up else "down",
        ))
    return pd.DataFrame(decisions)


def factor_decisions(country: str, markets: list[str], factors: list[str],
                     operations: pd.DataFrame, policy: str) -> pd.DataFrame:
    rows = []
    for operation in operations.itertuples(index=False):
        for market in markets:
            for factor in factors:
                candidate = operation.candidate
                rows.append({
                    "country": country, "policy": policy, "market": market,
                    "quarter": operation.quarter, "factor": factor,
                    "candidate": candidate,
                    "expression": (
                        factor if candidate == "original" else
                        canonical_expression(factor, candidate, "")
                    ),
                    "predicted_gain": operation.predicted_gain,
                })
    return pd.DataFrame(rows)


def country_inputs(country: str) -> dict:
    if country == "china":
        specification = json.loads((ROOT / "configs" / "factor_repair_cn.json").read_text())
        return {
            "markets": ["csi300", "csi500"],
            "data_root": ROOT / specification["data_root"],
            "first_year": 2021, "last_year": 2025,
            "evaluation_start": "2022Q1", "evaluation_end": "2025Q4",
            "evaluation_dates": ("2022-01-01", "2025-12-31"),
            "config": china_configuration(),
        }
    specification = json.loads((ROOT / "configs" / "factor_repair_us.json").read_text())
    return {
        "markets": ["sp500", "nasdaq100"],
        "data_root": ROOT / specification["data_root"],
        "first_year": 2012, "last_year": 2020,
        "evaluation_start": "2016Q1", "evaluation_end": "2020Q3",
        "evaluation_dates": ("2016-01-01", "2020-09-30"),
        "config": Config(**specification["config"]),
    }


def replay_country(country: str, inputs: dict,
                   decisions: pd.DataFrame) -> pd.DataFrame:
    daily_parts = []
    for market in inputs["markets"]:
        cfg = inputs["config"]
        if country == "china":
            raw, provenance = load_research_panel(
                inputs["data_root"], market, "2016-01-01", "2025-12-31"
            )
            prepared = Panel.from_frame(raw, cfg, provenance).frame
            factor_directions = china_directions(prepared, cfg, provenance)
        else:
            raw, provenance = load_research_panel(
                inputs["data_root"], market, *inputs["evaluation_dates"]
            )
            prepared = Panel.from_frame(raw, cfg, provenance).frame
            factor_directions = frozen_directions(
                cfg, inputs["data_root"], market, "2008-01-01", "2011-12-31"
            )
        start, end = inputs["evaluation_dates"]
        continuous = prepared[
            prepared.date.between(start, end) & (prepared.label_end <= pd.Timestamp(end))
        ].reset_index(drop=True)
        daily, _ = continuous_accounts(
            continuous, cfg, factor_directions, decisions, market,
            ["original", "market_state"],
        )
        daily["country"] = country
        daily_parts.append(daily)
        print(f"replayed {country}/{market}", flush=True)
    return pd.concat(daily_parts, ignore_index=True)


def metrics(values: pd.DataFrame) -> dict[str, float]:
    values = values.sort_values("date")
    net = values.net_return.to_numpy(float)
    benchmark = values.benchmark_return.to_numpy(float)
    excess = net - benchmark
    wealth = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    return {
        "net_total_return": float(wealth[-1] - 1),
        "annual_return": float(wealth[-1] ** (252 / len(net)) - 1),
        "sharpe": float(net.mean() / net.std(ddof=1) * np.sqrt(252)),
        "information_ratio": float(excess.mean() / excess.std(ddof=1) * np.sqrt(252)),
        "max_drawdown": float(np.max(1 - wealth / peak)),
        "mean_daily_turnover": float(values.turnover.mean()),
        "total_cost": float(values.cost.sum()),
    }


def summarize(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Average the two overlapping universes inside each country before metrics.
    columns = ["net_return", "benchmark_return", "turnover", "cost"]
    combined = daily.groupby(["country", "policy", "date"], as_index=False)[columns].mean()
    rows = []
    for (country, policy), values in combined.groupby(["country", "policy"]):
        rows.append({"country": country, "policy": policy, **metrics(values)})
    performance = pd.DataFrame(rows)
    originals = performance[performance.policy == "original"].set_index("country")
    for column in [
        "net_total_return", "annual_return", "sharpe", "information_ratio",
        "max_drawdown", "mean_daily_turnover", "total_cost",
    ]:
        performance[column + "_delta"] = [
            row[column] - originals.loc[row.country, column]
            for _, row in performance.iterrows()
        ]

    combined["quarter"] = pd.to_datetime(combined.date).dt.to_period("Q").astype(str)
    quarterly = combined.groupby(["country", "policy", "quarter"], as_index=False).agg(
        return_=("net_return", compound)
    )
    baseline = quarterly[quarterly.policy == "original"][
        ["country", "quarter", "return_"]
    ].rename(columns={"return_": "original_return"})
    quarterly = quarterly.merge(baseline, on=["country", "quarter"])
    quarterly["gain"] = quarterly.return_ - quarterly.original_return
    return performance, quarterly


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    all_decisions, all_daily, operation_rows, state_rows = [], [], [], []
    for country in ("china", "us"):
        inputs = country_inputs(country)
        history = candidate_history(country)
        state = raw_market_state(
            inputs["data_root"], inputs["markets"],
            inputs["first_year"], inputs["last_year"],
        )
        state["country"] = country
        state_rows.append(state)
        if country == "china":
            state_operations = fit_recent_mean_policy(
                history, inputs["evaluation_start"]
            )
        else:
            state_operations = fit_direction_policy(
                history, state, inputs["evaluation_start"]
            )
        state_operations["country"] = country
        state_operations["policy"] = "market_state"
        operation_rows.append(state_operations)
        factors = list(inputs["config"].factors)
        decisions = factor_decisions(
            country, inputs["markets"], factors,
            state_operations, "market_state",
        )
        all_decisions.append(decisions)
        all_daily.append(replay_country(country, inputs, decisions))

    decisions = pd.concat(all_decisions, ignore_index=True)
    operations = pd.concat(operation_rows, ignore_index=True)
    states = pd.concat(state_rows, ignore_index=True)
    daily = pd.concat(all_daily, ignore_index=True)
    performance, quarterly = summarize(daily)

    decisions.to_csv(OUTPUT / "decisions.csv", index=False, float_format="%.10f")
    operations.to_csv(OUTPUT / "operation_quarterly.csv", index=False, float_format="%.10f")
    states.to_csv(OUTPUT / "market_state.csv", index=False, float_format="%.10f")
    daily.to_csv(OUTPUT / "daily.csv", index=False, float_format="%.10f")
    performance.to_csv(OUTPUT / "performance.csv", index=False, float_format="%.10f")
    quarterly.to_csv(OUTPUT / "quarterly.csv", index=False, float_format="%.10f")

    print(performance[[
        "country", "policy", "net_total_return", "net_total_return_delta",
        "annual_return_delta", "sharpe_delta", "information_ratio_delta",
        "max_drawdown_delta",
    ]].to_string(index=False))
    print("\nQuarterly")
    print(quarterly[quarterly.policy != "original"].groupby(
        ["country", "policy"]
    ).gain.agg(["mean", "median", lambda x: float((x > 0).mean()), "count"]).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
