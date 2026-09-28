#!/usr/bin/env python3
"""Exploratory causal replay of market-specific repair-operation policies.

The experiment separates two decisions that the earlier selector mixed:

1. choose an operation family for the current market and quarter;
2. apply that one simple external repair to each original factor.

Every decision uses completed earlier quarters only.  This is an exploratory
diagnostic because the policy was designed after inspecting the first US
stress result; it is not a fresh confirmation test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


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
FEATURES = [
    "quarter_return",
    "annual_volatility",
    "max_drawdown",
    "end_regime",
    "last_20d_return",
    "cross_sectional_dispersion",
    "positive_stock_breadth",
]
STATE_RIDGE_ALPHA = 100.0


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
                "date", "asset", "eligible", "benchmark_return", "regime",
                "mark_return", "label_end",
            ])
            yearly.append(frame[frame.eligible].copy())
        frame = pd.concat(yearly, ignore_index=True)
        frame["date"] = pd.to_datetime(frame.date)
        frame["label_end"] = pd.to_datetime(frame.label_end)
        frame["quarter"] = frame.date.dt.to_period("Q").astype(str)
        daily = frame.groupby(["quarter", "date"], as_index=False).agg(
            label_end=("label_end", "max"),
            benchmark_return=("benchmark_return", "median"),
            regime=("regime", "median"),
            dispersion=("mark_return", "std"),
            breadth=("mark_return", lambda values: float((values > 0).mean())),
        )
        for quarter, values in daily.groupby("quarter"):
            values = values.sort_values("date")
            # A row dated on the last session of a quarter earns its
            # mark-to-next-open return only at the next quarter's first open.
            # The new repair is also deployed at that open, so that return is
            # not available to the decision.  Outcome-derived state features
            # therefore use only rows whose label has settled by quarter-end.
            # ``regime`` is already lagged feature data and may use the last
            # dated row without observing its forward return.
            quarter_end = pd.Period(quarter, freq="Q").end_time.normalize()
            settled = values[values.label_end <= quarter_end]
            if len(settled) < 2:
                raise ValueError(
                    f"Insufficient settled state observations for {market}/{quarter}"
                )
            returns = settled.benchmark_return.fillna(0).to_numpy(float)
            wealth = np.cumprod(1 + returns)
            peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
            rows.append({
                "market": market,
                "state_quarter": quarter,
                "quarter_return": compound(returns),
                "annual_volatility": float(returns.std(ddof=1) * np.sqrt(252)),
                "max_drawdown": float(np.max(1 - wealth / peak)),
                "end_regime": float(values.regime.tail(5).mean()),
                "last_20d_return": compound(returns[-20:]),
                "cross_sectional_dispersion": float(settled.dispersion.mean()),
                "positive_stock_breadth": float(settled.breadth.mean()),
            })
    state = pd.DataFrame(rows).groupby("state_quarter", as_index=False)[
        FEATURES
    ].mean()
    state["quarter"] = (
        pd.PeriodIndex(state.state_quarter, freq="Q") + 1
    ).astype(str)
    return state


def fit_state_policy(history: pd.DataFrame, state: pd.DataFrame,
                     evaluation_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    targets = history.groupby(
        ["quarter", "candidate"], as_index=False
    ).test_gain.mean().pivot(
        index="quarter", columns="candidate", values="test_gain"
    ).reset_index()
    table = targets.merge(state, on="quarter", validate="one_to_one").sort_values("quarter")
    decisions, forecasts = [], []
    for current in table.itertuples(index=False):
        if current.quarter < evaluation_start:
            continue
        past = table[table.quarter < current.quarter]
        x = past[FEATURES].to_numpy(float)
        current_x = np.asarray([getattr(current, name) for name in FEATURES]).reshape(1, -1)
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale == 0] = 1
        predictions = {}
        for candidate in CANDIDATES:
            model = Ridge(alpha=STATE_RIDGE_ALPHA).fit(
                (x - mean) / scale, past[candidate].to_numpy(float)
            )
            predictions[candidate] = float(model.predict((current_x - mean) / scale)[0])
            forecasts.append({
                "quarter": current.quarter,
                "candidate": candidate,
                "predicted_gain": predictions[candidate],
                "realized_mean_gain": float(getattr(current, candidate)),
                "history_quarters": len(past),
            })
        best = max(predictions, key=predictions.get)
        selected = best if predictions[best] > 0 else "original"
        decisions.append({
            "quarter": current.quarter,
            "candidate": selected,
            "predicted_gain": max(predictions.values()),
            "realized_mean_gain": (
                0.0 if selected == "original" else float(getattr(current, selected))
            ),
            "history_quarters": len(past),
        })
    return pd.DataFrame(decisions), pd.DataFrame(forecasts)


def fit_prior_policy(history: pd.DataFrame, evaluation_start: str) -> pd.DataFrame:
    result = []
    for quarter in sorted(history.loc[history.quarter >= evaluation_start, "quarter"].unique()):
        means = history[history.quarter < quarter].groupby("candidate").test_gain.mean()
        best = str(means.idxmax())
        selected = best if means[best] > 0 else "original"
        realized = history[
            (history.quarter == quarter) & (history.candidate == selected)
        ].test_gain.mean() if selected != "original" else 0.0
        result.append({
            "quarter": quarter, "candidate": selected,
            "predicted_gain": float(means.max()), "realized_mean_gain": float(realized),
            "history_quarters": int(history[history.quarter < quarter].quarter.nunique()),
        })
    return pd.DataFrame(result)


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
            ["original", "market_prior", "market_state"],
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
    all_decisions, all_daily, operation_rows, forecast_rows, state_rows = [], [], [], [], []
    for country in ("china", "us"):
        inputs = country_inputs(country)
        history = candidate_history(country)
        state = raw_market_state(
            inputs["data_root"], inputs["markets"],
            inputs["first_year"], inputs["last_year"],
        )
        state["country"] = country
        state_rows.append(state)
        state_operations, forecasts = fit_state_policy(
            history, state, inputs["evaluation_start"]
        )
        prior_operations = fit_prior_policy(history, inputs["evaluation_start"])
        state_operations["country"] = country
        state_operations["policy"] = "market_state"
        prior_operations["country"] = country
        prior_operations["policy"] = "market_prior"
        forecasts["country"] = country
        operation_rows += [state_operations, prior_operations]
        forecast_rows.append(forecasts)
        factors = list(inputs["config"].factors)
        decisions = pd.concat([
            factor_decisions(country, inputs["markets"], factors,
                             prior_operations, "market_prior"),
            factor_decisions(country, inputs["markets"], factors,
                             state_operations, "market_state"),
        ], ignore_index=True)
        all_decisions.append(decisions)
        all_daily.append(replay_country(country, inputs, decisions))

    decisions = pd.concat(all_decisions, ignore_index=True)
    operations = pd.concat(operation_rows, ignore_index=True)
    forecasts = pd.concat(forecast_rows, ignore_index=True)
    states = pd.concat(state_rows, ignore_index=True)
    daily = pd.concat(all_daily, ignore_index=True)
    performance, quarterly = summarize(daily)

    decisions.to_csv(OUTPUT / "decisions.csv", index=False, float_format="%.10f")
    operations.to_csv(OUTPUT / "operation_quarterly.csv", index=False, float_format="%.10f")
    forecasts.to_csv(OUTPUT / "operation_forecasts.csv", index=False, float_format="%.10f")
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
