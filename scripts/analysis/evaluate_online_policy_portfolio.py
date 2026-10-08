#!/usr/bin/env python3
"""Exact daily-account replay for the causal online repair policies.

Development mode rebuilds the equal-weight 42-factor account from the saved
online decisions without resetting holdings at quarter boundaries. Stress mode
freezes the primary Top-8 policy, applies it to the
existing BaoStock 2026Q1-Q2 data, and allows Q2 to learn from the completed
full-information Q1 candidate outcomes.  The 2026 run is a cross-data-source
stress test because the period was already used in earlier rule analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from factor_repair.config import Config  # noqa: E402
from factor_repair.data import Panel  # noqa: E402
from factor_repair.evaluation import Evaluator  # noqa: E402
from factor_repair.evaluation import portfolio  # noqa: E402
from factor_repair.expressions import evaluate  # noqa: E402
from factor_repair.periods import sliding_periods  # noqa: E402
from factor_repair.research_data import load_research_panel  # noqa: E402


SPEC = ROOT / "configs" / "factor_repair_cn.json"
OUTPUT = ROOT / "runs" / "development_diagnostics"
AUTHOR_ROOT = ROOT / "data" / "research_cn_alpha158_3d5d10d_v3"
HOLDOUT_ROOT = ROOT / "data" / "research_baostock_2025m11_2026h1_v1"
CONDITION_PANEL = ROOT / "plots" / "multiround_repair" / "diagnostics"
DEVELOPMENT_STARTS = pd.date_range("2022-01-01", "2025-10-01", freq="3MS")
STRESS_STARTS = pd.to_datetime(["2026-01-01", "2026-04-01"])
FINAL_POLICY_NAME = "hierarchical_risk_top8"
DEVELOPMENT_POLICIES = [
    "original",
    "existing_time_neighborhood_gate",
    FINAL_POLICY_NAME,
    "eb_lcb_conservative_top8",
    "eb_lcb_balanced_top10",
    "eb_mean_coverage_top12",
    "eb_lcb_balanced_partial",
]
CONTINUOUS_POLICIES = [
    "original", FINAL_POLICY_NAME,
]
STRESS_POLICIES = {
    FINAL_POLICY_NAME: {
        "prior_strength": 4.0, "uncertainty_penalty": 1.0, "top_k": 8,
        "common_conditions_only": True, "require_positive_mean": True,
    },
}
COMMON_CONDITIONAL_CANDIDATES = {
    "liquidity_high_soft", "liquidity_low_soft",
    "volatility_high_soft", "volatility_low_soft",
}


def canonical_expression(factor: str, candidate: str, expression: str) -> str:
    conditions = {
        "liquidity_high_soft": "gt(liquidity, 0)",
        "liquidity_low_soft": "lt(liquidity, 0)",
        "volatility_high_soft": "gt(volatility, 0)",
        "volatility_low_soft": "lt(volatility, 0)",
    }
    if candidate in conditions:
        return f"({factor}) * (1 + 0.5 * {conditions[candidate]})"
    return expression


def schedule(start: pd.Timestamp) -> dict[str, list[str]]:
    return sliding_periods(
        start.strftime("%Y-%m-%d"), "2016-01-01", history_months=12,
        train_months=6, explore_months=6, confirm_months=3, test_months=3,
        fixed_calibration_end="2018-09-30",
    )


def subset(frame: pd.DataFrame, start: str, end: str, name: str) -> pd.DataFrame:
    end_time = pd.Timestamp(end)
    result = frame[
        frame.date.between(start, end) & (frame.label_end <= end_time)
    ].reset_index(drop=True)
    if result.date.nunique() < 10:
        raise ValueError(f"Insufficient dates in {name}: {start}--{end}")
    return result


def compound(values: pd.Series) -> float:
    return float(np.prod(1 + values.to_numpy(float)) - 1)


def average_accounts(accounts: list[pd.DataFrame]) -> pd.DataFrame:
    columns = [
        "net_return", "benchmark_return", "excess_return", "turnover", "cost",
        "cash_weight", "stale_weight",
    ]
    return pd.DataFrame({
        column: pd.concat([account[column] for account in accounts], axis=1).mean(axis=1)
        for column in columns
    })


def blend_account(original: pd.DataFrame, repaired: pd.DataFrame,
                  intensity: float) -> pd.DataFrame:
    if intensity <= 0:
        return original
    if intensity >= 1:
        return repaired
    result = original.copy()
    for column in result.columns:
        result[column] = (
            (1 - intensity) * original[column] + intensity * repaired[column]
        )
    return result


def performance(frame: pd.DataFrame) -> dict[str, float]:
    net = frame.net_return.to_numpy(float)
    benchmark = frame.benchmark_return.to_numpy(float)
    excess = net - benchmark
    wealth = np.cumprod(1 + net)
    benchmark_wealth = np.cumprod(1 + benchmark)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    volatility = float(net.std(ddof=1))
    excess_volatility = float(excess.std(ddof=1))
    return {
        "trading_days": len(frame),
        "net_total_return": float(wealth[-1] - 1),
        "annual_return": float(wealth[-1] ** (252 / len(frame)) - 1),
        "net_excess_total_return": float(wealth[-1] - benchmark_wealth[-1]),
        "annual_excess_return": float(excess.mean() * 252),
        "sharpe": float(net.mean() / volatility * np.sqrt(252)),
        "information_ratio": float(
            excess.mean() / excess_volatility * np.sqrt(252)
        ),
        "annual_volatility": float(volatility * np.sqrt(252)),
        "max_drawdown": float(np.max(1 - wealth / peak)),
        "mean_daily_turnover": float(frame.turnover.mean()),
        "total_cost": float(frame.cost.sum()),
        "mean_cash_weight": float(frame.cash_weight.mean()),
        "max_stale_weight": float(frame.stale_weight.max()),
    }


def configuration() -> Config:
    specification = json.loads(SPEC.read_text())
    values = dict(specification["config"])
    values["dynamic_conditions"] = False
    return Config(**values)


def directions(prepared: pd.DataFrame, cfg: Config, provenance: dict) -> dict[str, int]:
    first = schedule(pd.Timestamp("2022-01-01"))
    calibration = Evaluator(
        Panel(prepared, {
            "calibration": subset(prepared, *first["calibration"], "calibration")
        }, {}, provenance), cfg,
    )
    result = {}
    for factor in cfg.factors:
        positive = calibration.economic_score(factor, "calibration")
        negative = calibration.economic_score(f"0 - {factor}", "calibration")
        result[factor] = int(
            positive[cfg.risk_adjusted_metric] >= negative[cfg.risk_adjusted_metric]
        ) * 2 - 1
    return result


def daily_rows(market: str, quarter: str, policy: str,
               account: pd.DataFrame) -> list[dict]:
    rows = []
    for date, values in account.iterrows():
        rows.append({
            "date": str(pd.Timestamp(date).date()),
            "market": market,
            "quarter": quarter,
            "policy": policy,
            **{column: float(values[column]) for column in account.columns},
        })
    return rows


def summarize_daily(daily: pd.DataFrame, status: str) -> pd.DataFrame:
    rows = []
    for (market, policy), values in daily.groupby(["market", "policy"]):
        rows.append({
            "status": status,
            "market": market,
            "policy": policy,
            **performance(values.sort_values("date")),
        })
    if daily.market.nunique() == 2:
        account_columns = [
            "net_return", "benchmark_return", "excess_return", "turnover",
            "cost", "cash_weight", "stale_weight",
        ]
        combined = daily.groupby(["date", "policy"], as_index=False)[
            account_columns
        ].mean()
        for policy, values in combined.groupby("policy"):
            rows.append({
                "status": status,
                "market": "combined_equal_weight",
                "policy": policy,
                **performance(values.sort_values("date")),
            })
    return pd.DataFrame(rows)


def continuous_accounts(frame: pd.DataFrame, cfg: Config,
                        factor_directions: dict[str, int],
                        decisions: pd.DataFrame, market: str,
                        policies: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute each factor sleeve once while its expression changes by quarter."""
    if frame.empty or not frame.date.is_monotonic_increasing:
        raise ValueError(f"{market} continuous panel is empty or not date-sorted")
    observed_quarters = sorted(frame.date.dt.to_period("Q").astype(str).unique())
    for policy in policies:
        if policy == "original":
            continue
        policy_decisions = decisions[
            (decisions.policy == policy) & (decisions.market == market)
        ]
        keys = ["quarter", "factor"]
        if policy_decisions.duplicated(keys).any():
            raise ValueError(f"{policy}/{market} contains duplicate decisions")
        if (
            set(policy_decisions.quarter) != set(observed_quarters)
            or set(policy_decisions.factor) != set(cfg.factors)
            or len(policy_decisions) != len(observed_quarters) * len(cfg.factors)
        ):
            raise ValueError(
                f"{policy}/{market} does not cover every observed quarter and factor"
            )

    evaluator = Evaluator(
        Panel(frame, {"continuous": frame}, {}, {"execution": "continuous"}), cfg
    )
    evaluator.set_factor_directions(factor_directions)
    environment = evaluator.env("continuous")
    date_quarters = frame.date.dt.to_period("Q").astype(str).to_numpy()
    signal_cache: dict[str, np.ndarray] = {}

    def signal(expression: str) -> np.ndarray:
        if expression not in signal_cache:
            signal_cache[expression] = evaluate(expression, environment)
        return signal_cache[expression]

    policy_factor_accounts: dict[str, dict[str, pd.DataFrame]] = {
        policy: {} for policy in policies
    }
    for factor in cfg.factors:
        base_signal = signal(factor)
        original_account = portfolio(frame, base_signal, cfg)
        policy_factor_accounts["original"][factor] = original_account
        for policy in policies:
            if policy == "original":
                continue
            deployed_signal = base_signal.copy()
            factor_decisions = decisions[
                (decisions.policy == policy)
                & (decisions.market == market)
                & (decisions.factor == factor)
            ]
            for row in factor_decisions.itertuples(index=False):
                mask = date_quarters == row.quarter
                deployed_signal[mask] = signal(row.expression)[mask]
            policy_factor_accounts[policy][factor] = portfolio(
                frame, deployed_signal, cfg
            )
        # Every repaired formula contains this factor exactly once. No later
        # sleeve can reuse these arrays; retaining them scales memory with all
        # factors × all quarterly formulas instead of one factor at a time.
        signal_cache.clear()

    daily_output, factor_quarterly = [], []
    for policy in policies:
        account = average_accounts([
            policy_factor_accounts[policy][factor] for factor in cfg.factors
        ])
        for quarter in sorted(pd.Series(account.index).dt.to_period("Q").astype(str).unique()):
            selected_dates = pd.Series(account.index).dt.to_period("Q").astype(str).to_numpy() == quarter
            for factor in cfg.factors:
                pnl = policy_factor_accounts[policy][factor]
                factor_quarterly.append({
                    "market": market, "quarter": quarter, "policy": policy,
                    "factor": factor,
                    "return": compound(pnl.loc[selected_dates, "net_return"]),
                })
        daily_output += daily_rows(market, "continuous", policy, account)
    return pd.DataFrame(daily_output), pd.DataFrame(factor_quarterly)


def continuous_summaries(daily: pd.DataFrame, factor_quarterly: pd.DataFrame,
                         decisions: pd.DataFrame, prefix: str,
                         status: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dated = daily.copy()
    dated["quarter"] = pd.to_datetime(dated.date).dt.to_period("Q").astype(str)
    returns = dated.groupby(["market", "quarter", "policy"], as_index=False).agg(
        policy_return=("net_return", compound),
        turnover=("turnover", "mean"),
        cost=("cost", "sum"),
    )
    original = returns[returns.policy == "original"][
        ["market", "quarter", "policy_return", "turnover", "cost"]
    ].rename(columns={
        "policy_return": "original_return",
        "turnover": "original_turnover",
        "cost": "original_cost",
    })
    quarterly = returns.merge(original, on=["market", "quarter"])
    quarterly["gain"] = quarterly.policy_return - quarterly.original_return
    quarterly["turnover_delta"] = quarterly.turnover - quarterly.original_turnover
    quarterly["cost_delta"] = quarterly.cost - quarterly.original_cost
    decision_counts = (
        decisions.assign(changed=decisions.candidate != "original")
        .groupby(["policy", "market", "quarter"], as_index=False)
        .changed.sum()
        .rename(columns={"changed": "changed_factors"})
    )
    quarterly = quarterly.merge(
        decision_counts,
        on=["policy", "market", "quarter"],
        how="left",
        validate="one_to_one",
    )
    quarterly["changed_factors"] = (
        quarterly.changed_factors.fillna(0).astype(int)
    )

    originals = factor_quarterly[factor_quarterly.policy == "original"][
        ["market", "quarter", "factor", "return"]
    ].rename(columns={"return": "original_return"})
    factor_result = factor_quarterly.merge(
        originals, on=["market", "quarter", "factor"]
    )
    factor_result["gain"] = factor_result["return"] - factor_result.original_return
    deployed = decisions[decisions.candidate != "original"][
        ["policy", "market", "quarter", "factor"]
    ].assign(changed=True)
    factor_result = factor_result.merge(
        deployed, on=["policy", "market", "quarter", "factor"], how="left"
    )
    factor_result["changed"] = factor_result.changed.fillna(False).astype(bool)

    performance_frame = summarize_daily(dated, status)
    summary_rows = []
    for policy, values in quarterly[quarterly.policy != "original"].groupby("policy"):
        calendar = values.groupby("quarter").gain.mean()
        selected = factor_result[
            (factor_result.policy == policy) & factor_result.changed
        ]
        independent = selected.groupby(["quarter", "factor"]).gain.mean()
        summary_rows.append({
            "status": status,
            "policy": policy,
            "market_quarters": len(values),
            "winning_market_quarters": int((values.gain > 0).sum()),
            "mean_market_quarter_gain": float(values.gain.mean()),
            "median_market_quarter_gain": float(values.gain.median()),
            "worst_market_quarter_gain": float(values.gain.min()),
            "mean_market_quarter_turnover_delta": float(
                values.turnover_delta.mean()
            ),
            "total_cost_delta": float(values.cost_delta.sum()),
            "calendar_quarters": len(calendar),
            "winning_calendar_quarters": int((calendar > 0).sum()),
            "calendar_quarter_sign_pvalue": float(scipy_stats.binomtest(
                int((calendar > 0).sum()), len(calendar), 0.5
            ).pvalue) if len(calendar) else np.nan,
            "calendar_quarter_t_pvalue": float(
                scipy_stats.ttest_1samp(calendar, 0).pvalue
            ) if len(calendar) > 1 else np.nan,
            "deployed_market_rows": len(selected),
            "deployment_coverage": float(
                len(selected)
                / len(factor_result[factor_result.policy == policy])
            ),
            "continuous_sleeve_success_rate_market_rows": float(
                (selected.gain > 0).mean()
            ),
            "continuous_sleeve_mean_gain_market_rows": float(
                selected.gain.mean()
            ),
            "independent_factor_calendar_decisions": len(independent),
            "continuous_sleeve_success_rate_clustered": float(
                (independent > 0).mean()
            ),
            "continuous_sleeve_mean_gain_clustered": float(independent.mean()),
        })
    summary = pd.DataFrame(summary_rows)
    daily.to_csv(OUTPUT / f"{prefix}_daily.csv", index=False)
    quarterly.to_csv(OUTPUT / f"{prefix}_quarterly.csv", index=False)
    factor_result.to_csv(OUTPUT / f"{prefix}_factor_quarterly.csv", index=False)
    performance_frame.to_csv(OUTPUT / f"{prefix}_performance.csv", index=False)
    performance_metrics = [
        "net_total_return", "annual_return", "net_excess_total_return",
        "annual_excess_return", "sharpe", "information_ratio",
        "annual_volatility", "max_drawdown", "mean_daily_turnover", "total_cost",
        "mean_cash_weight", "max_stale_weight",
    ]
    original_performance = performance_frame[
        performance_frame.policy == "original"
    ][["market", *performance_metrics]].rename(
        columns={metric: f"original_{metric}" for metric in performance_metrics}
    )
    performance_delta = performance_frame[
        performance_frame.policy != "original"
    ].merge(original_performance, on="market", validate="many_to_one")
    for metric in performance_metrics:
        performance_delta[f"{metric}_delta"] = (
            performance_delta[metric] - performance_delta[f"original_{metric}"]
        )
    performance_delta.to_csv(
        OUTPUT / f"{prefix}_performance_delta.csv", index=False
    )
    summary.to_csv(OUTPUT / f"{prefix}_summary.csv", index=False)
    return quarterly, performance_frame, summary


def run_development_reset_diagnostic(
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Legacy quarter-reset replay; never used as an authoritative result."""
    decisions = pd.read_csv(OUTPUT / "agent_online_decisions.csv")
    decisions = decisions[
        decisions.policy.isin(DEVELOPMENT_POLICIES[1:])
    ].set_index(["policy", "market", "quarter", "factor"])
    specification = json.loads(SPEC.read_text())
    daily_output, quarterly_output = [], []

    for market in ("csi300", "csi500"):
        cfg = configuration()
        first, last = schedule(DEVELOPMENT_STARTS[0]), schedule(DEVELOPMENT_STARTS[-1])
        raw, provenance = load_research_panel(
            ROOT / specification["data_root"], market,
            first["calibration"][0], last["test"][1],
        )
        prepared = Panel.from_frame(raw, cfg, provenance).frame
        factor_directions = directions(prepared, cfg, provenance)

        for start in DEVELOPMENT_STARTS:
            quarter = str(start.to_period("Q"))
            evaluator = Evaluator(
                Panel(prepared, {
                    "test": subset(prepared, *schedule(start)["test"], "test")
                }, {}, provenance), cfg,
            )
            evaluator.set_factor_directions(factor_directions)
            cache = {factor: evaluator.pnl(factor, "test") for factor in cfg.factors}
            original = average_accounts([cache[factor] for factor in cfg.factors])
            daily_output += daily_rows(market, quarter, "original", original)
            original_return = compound(original.net_return)
            quarterly_output.append({
                "market": market, "quarter": quarter, "policy": "original",
                "changed_factors": 0, "original_return": original_return,
                "policy_return": original_return, "gain": 0.0,
            })

            for policy in DEVELOPMENT_POLICIES[1:]:
                accounts, changed = [], 0
                for factor in cfg.factors:
                    decision = decisions.loc[(policy, market, quarter, factor)]
                    expression = decision.expression
                    intensity = float(decision.intensity)
                    changed += int(decision.candidate != "original")
                    if expression not in cache:
                        cache[expression] = evaluator.pnl(expression, "test")
                    accounts.append(blend_account(
                        cache[factor], cache[expression], intensity
                    ))
                account = average_accounts(accounts)
                policy_return = compound(account.net_return)
                daily_output += daily_rows(market, quarter, policy, account)
                quarterly_output.append({
                    "market": market, "quarter": quarter, "policy": policy,
                    "changed_factors": changed,
                    "original_return": original_return,
                    "policy_return": policy_return,
                    "gain": policy_return - original_return,
                })
            print(f"development {market} {quarter} expressions={len(cache)}", flush=True)

    daily = pd.DataFrame(daily_output)
    quarterly = pd.DataFrame(quarterly_output)
    summary = summarize_daily(daily, "development_replay_not_confirmatory")
    daily.to_csv(OUTPUT / "agent_online_reset_diagnostic_daily.csv", index=False)
    quarterly.to_csv(OUTPUT / "agent_online_reset_diagnostic_quarterly.csv", index=False)
    summary.to_csv(OUTPUT / "agent_online_reset_diagnostic_performance.csv", index=False)

    quarter_summary = []
    for policy, values in quarterly.groupby("policy"):
        quarter_summary.append({
            "policy": policy,
            "market_quarters": len(values),
            "winning_market_quarters": int((values.gain > 0).sum()),
            "market_quarter_win_rate": float((values.gain > 0).mean()),
            "mean_market_quarter_gain": float(values.gain.mean()),
            "median_market_quarter_gain": float(values.gain.median()),
            "worst_market_quarter_gain": float(values.gain.min()),
            "best_market_quarter_gain": float(values.gain.max()),
        })
    pd.DataFrame(quarter_summary).to_csv(
        OUTPUT / "agent_online_reset_diagnostic_summary.csv", index=False
    )
    return daily, quarterly, summary


def audit_final_decisions(decisions: pd.DataFrame) -> None:
    main = decisions[decisions.policy == FINAL_POLICY_NAME].copy()
    expected = 2 * 16 * 42
    if len(main) != expected:
        raise ValueError(f"Expected {expected} final-policy rows, found {len(main)}")
    if main[["market", "quarter", "factor"]].duplicated().any():
        raise ValueError("Final-policy decision keys are not unique")
    counts = main.groupby(["market", "quarter"]).factor.size()
    if not (counts == 42).all() or len(counts) != 32:
        raise ValueError("Incomplete 2-market x 16-quarter x 42-factor decision grid")
    changed = main[main.candidate != "original"]
    if (changed.groupby(["market", "quarter"]).size() > 8).any():
        raise ValueError("Final policy exceeds its eight-factor repair budget")
    if not set(changed.candidate) <= COMMON_CONDITIONAL_CANDIDATES:
        raise ValueError("Final policy used a candidate outside the common four-arm library")
    if not (changed.predicted_mean > 0).all():
        raise ValueError("Final policy deployed a nonpositive predicted-mean repair")
    if not changed.expression.str.contains(r"\* \(1 \+ 0\.5 \*", regex=True).all():
        raise ValueError("Final condition expressions are not in canonical factored form")
    if not (
        main.history_max_quarter_index < main.decision_quarter_index
    ).all():
        raise ValueError("A decision used a current or future quarter")
    cross_market = main.pivot(
        index=["quarter", "factor"], columns="market", values="candidate"
    )
    if cross_market.isna().any().any() or not (
        cross_market["csi300"] == cross_market["csi500"]
    ).all():
        raise ValueError("Clustered history produced different cross-market decisions")
    for row in changed.itertuples(index=False):
        if row.expression.count(f"({row.factor})") != 1:
            raise ValueError(
                f"Repair for {row.factor} does not contain A exactly once"
            )
    complexity = changed[[
        "complexity_nodes", "complexity_depth", "base_factor_occurrences",
        "condition_calls",
    ]]
    if not (
        (complexity.complexity_nodes == 9).all()
        and (complexity.complexity_depth == 5).all()
        and (complexity.base_factor_occurrences == 1).all()
        and (complexity.condition_calls == 1).all()
    ):
        raise ValueError("Final repairs violate the frozen complexity metadata")


def run_development_continuous() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    decisions = pd.read_csv(OUTPUT / "agent_online_decisions.csv")
    audit_final_decisions(decisions)
    selected_decisions = decisions[
        decisions.policy.isin(CONTINUOUS_POLICIES[1:])
    ].copy()
    specification = json.loads(SPEC.read_text())
    daily_parts, factor_parts = [], []
    for market in ("csi300", "csi500"):
        cfg = configuration()
        raw, provenance = load_research_panel(
            ROOT / specification["data_root"], market,
            "2016-01-01", "2025-12-31",
        )
        prepared = Panel.from_frame(raw, cfg, provenance).frame
        factor_directions = directions(prepared, cfg, provenance)
        continuous = prepared[
            prepared.date.between("2022-01-01", "2025-12-31")
        ].reset_index(drop=True)
        daily, factor_quarterly = continuous_accounts(
            continuous, cfg, factor_directions, selected_decisions,
            market, CONTINUOUS_POLICIES,
        )
        daily_parts.append(daily)
        factor_parts.append(factor_quarterly)
        print(f"continuous development {market} dates={continuous.date.nunique()}", flush=True)
    daily = pd.concat(daily_parts, ignore_index=True)
    factor_quarterly = pd.concat(factor_parts, ignore_index=True)
    return continuous_summaries(
        daily, factor_quarterly, selected_decisions,
        "agent_online_continuous",
        "continuous_development_replay_not_confirmatory",
    )


def condition_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = sorted(CONDITION_PANEL.glob("*_repair_candidate_panel_conditions.csv"))
    if len(paths) != 2:
        raise ValueError(f"Expected two condition panels, found {paths}")
    history = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    required = {"market", "quarter", "factor", "candidate", "expression", "test_gain"}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"Condition history is missing {sorted(missing)}")
    keys = ["market", "quarter", "factor", "candidate"]
    if history.duplicated(keys).any():
        raise ValueError("Condition history contains duplicate candidate outcomes")
    common = history[history.candidate.isin(COMMON_CONDITIONAL_CANDIDATES)].copy()
    counts = common.groupby(["market", "quarter", "factor"]).candidate.nunique()
    if len(counts) != 2 * 20 * 42 or not (counts == 4).all():
        raise ValueError("The common four-arm condition history is incomplete")
    history = common
    history["quarter_index"] = (
        history.quarter.str[:4].astype(int) * 4 + history.quarter.str[-1].astype(int)
    )
    expressions = history[["factor", "candidate", "expression"]].drop_duplicates()
    expressions["expression"] = [
        canonical_expression(row.factor, row.candidate, row.expression)
        for row in expressions.itertuples(index=False)
    ]
    expressions = expressions.drop_duplicates(["factor", "candidate"])
    expression_counts = expressions.groupby("factor").candidate.nunique()
    if len(expression_counts) != 42 or not (expression_counts == 4).all():
        raise ValueError("Each factor must have exactly four canonical repair expressions")
    return history[[
        "market", "quarter", "quarter_index", "factor", "candidate", "test_gain"
    ]].copy(), expressions


def weighted_group(frame: pd.DataFrame, keys: list[str], prefix: str = "") -> pd.DataFrame:
    values = frame.copy()
    values["wy"] = values.weight * values.test_gain
    values["wy2"] = values.weight * values.test_gain.pow(2)
    values["wwin"] = values.weight * (values.test_gain > 0)
    result = values.groupby(keys, as_index=False)[["weight", "wy", "wy2", "wwin"]].sum()
    result[f"{prefix}n"] = result.weight
    result[f"{prefix}mean"] = result.wy / result.weight
    result[f"{prefix}win"] = result.wwin / result.weight
    result[f"{prefix}variance"] = (
        result.wy2 / result.weight - result[f"{prefix}mean"].pow(2)
    ).clip(lower=0)
    return result.drop(columns=["weight", "wy", "wy2", "wwin"])


def frozen_policy(history: pd.DataFrame, expressions: pd.DataFrame,
                  current_index: int, prior_strength: float,
                  uncertainty_penalty: float, top_k: int,
                  common_conditions_only: bool,
                  require_positive_mean: bool) -> pd.DataFrame:
    past = history[history.quarter_index < current_index].copy()
    past = past.groupby(
        ["quarter_index", "quarter", "factor", "candidate"], as_index=False
    ).test_gain.mean()
    if common_conditions_only:
        past = past[past.candidate.isin(COMMON_CONDITIONAL_CANDIDATES)].copy()
    past["weight"] = np.exp(-(current_index - past.quarter_index) / 1.0)
    relation = weighted_group(past, ["factor", "candidate"])
    prior = weighted_group(past, ["candidate"], "global_")
    scores = relation.merge(prior, on="candidate")
    denominator = scores.n + prior_strength
    scores["predicted_mean"] = (
        scores.n * scores["mean"] + prior_strength * scores.global_mean
    ) / denominator
    pooled_variance = (
        scores.n * scores.variance + prior_strength * scores.global_variance
    ) / denominator
    scores["score"] = scores.predicted_mean - uncertainty_penalty * np.sqrt(
        pooled_variance / denominator
    )
    scores["predicted_probability"] = (
        scores.n * scores.win + prior_strength * scores.global_win
    ) / denominator
    best = scores.loc[scores.groupby("factor").score.idxmax()]
    if require_positive_mean:
        best = best[best.predicted_mean > 0]
    best = best.nlargest(top_k, "score")
    result = best.merge(expressions, on=["factor", "candidate"], how="left")
    result["expression"] = [
        canonical_expression(row.factor, row.candidate, row.expression)
        for row in result.itertuples()
    ]
    return result


def load_stress_market(market: str, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    author_raw, author_provenance = load_research_panel(
        AUTHOR_ROOT, market, "2016-01-01", "2025-12-31"
    )
    holdout_raw, holdout_provenance = load_research_panel(
        HOLDOUT_ROOT, market, "2025-12-01", "2026-06-30"
    )
    author = Panel.from_frame(author_raw, cfg, author_provenance).frame
    holdout = Panel.from_frame(holdout_raw, cfg, holdout_provenance).frame
    factor_directions = directions(author, cfg, author_provenance)
    return author, holdout, factor_directions


def run_stress_continuous(decisions: pd.DataFrame,
                          market_data: dict,
                          cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    main = decisions[decisions.policy == FINAL_POLICY_NAME]
    changed = main[main.changed]
    if (changed.groupby(["market", "quarter"]).size() > 8).any():
        raise ValueError("2026 final policy exceeds the repair budget")
    if not set(changed.candidate) <= COMMON_CONDITIONAL_CANDIDATES:
        raise ValueError("2026 final policy left the common four-arm library")
    if not (changed.predicted_mean > 0).all():
        raise ValueError("2026 final policy deployed a nonpositive forecast")

    policies = ["original", *STRESS_POLICIES]
    daily_parts, factor_parts = [], []
    for market, (_, holdout, factor_directions) in market_data.items():
        continuous = holdout[
            holdout.date.between("2026-01-01", "2026-06-30")
        ].reset_index(drop=True)
        daily, factor_quarterly = continuous_accounts(
            continuous, cfg, factor_directions, decisions,
            market, policies,
        )
        daily_parts.append(daily)
        factor_parts.append(factor_quarterly)
        print(f"continuous stress {market} dates={continuous.date.nunique()}", flush=True)
    daily = pd.concat(daily_parts, ignore_index=True)
    factor_quarterly = pd.concat(factor_parts, ignore_index=True)
    return continuous_summaries(
        daily, factor_quarterly, decisions,
        "agent_online_2026_continuous",
        "continuous_cross_source_stress_not_fresh_confirmation",
    )


def audit_stress_decisions(decisions: pd.DataFrame) -> None:
    main = decisions[decisions.policy == FINAL_POLICY_NAME].copy()
    if len(main) != 2 * 2 * 42:
        raise ValueError("2026 stress decisions must cover 2 markets x 2 quarters x 42 factors")
    keys = ["market", "quarter", "factor"]
    if main.duplicated(keys).any():
        raise ValueError("2026 stress decisions are not unique")
    changed = main[main.changed]
    if (changed.groupby(["market", "quarter"]).size() > 8).any():
        raise ValueError("2026 stress policy exceeded the eight-factor budget")
    if not set(changed.candidate).issubset(COMMON_CONDITIONAL_CANDIDATES):
        raise ValueError("2026 stress policy left the common four-repair library")
    if not (changed.predicted_mean > 0).all():
        raise ValueError("2026 stress policy deployed a nonpositive forecast")
    if not (
        main.history_max_quarter_index < main.decision_quarter_index
    ).all():
        raise ValueError("2026 stress decision used current or future outcomes")
    cross_market = main.pivot(
        index=["quarter", "factor"], columns="market", values="candidate"
    )
    if cross_market.isna().any().any() or not (
        cross_market["csi300"] == cross_market["csi500"]
    ).all():
        raise ValueError("2026 stress policy differs across markets")
    for row in changed.itertuples(index=False):
        if row.expression.count(f"({row.factor})") != 1:
            raise ValueError("2026 stress repair does not contain A exactly once")
    if not (
        (changed.complexity_nodes == 9).all()
        and (changed.complexity_depth == 5).all()
        and (changed.base_factor_occurrences == 1).all()
        and (changed.condition_calls == 1).all()
    ):
        raise ValueError("2026 stress repairs violate the complexity metadata")


def run_stress_2026() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = configuration()
    history, expressions = condition_history()
    market_data = {
        market: load_stress_market(market, cfg) for market in ("csi300", "csi500")
    }
    candidate_rows, decision_rows, daily_output, quarterly_output = [], [], [], []

    for start in STRESS_STARTS:
        quarter = str(start.to_period("Q"))
        current_index = start.year * 4 + start.quarter
        history_max_index = int(history.quarter_index.max())
        selected_by_policy = {
            name: frozen_policy(
                history, expressions, current_index, **parameters
            ).set_index("factor")
            for name, parameters in STRESS_POLICIES.items()
        }
        completed_rows = []

        for market, (author, holdout, factor_directions) in market_data.items():
            test_start, test_end = schedule(start)["test"]
            source = holdout if pd.Timestamp(test_start) >= pd.Timestamp("2026-01-01") else author
            evaluator = Evaluator(
                Panel(pd.DataFrame(), {
                    "test": subset(source, test_start, test_end, "test")
                }, {}, {"source": "BaoStock official API snapshot"}), cfg,
            )
            evaluator.set_factor_directions(factor_directions)
            cache = {factor: evaluator.pnl(factor, "test") for factor in cfg.factors}
            original = average_accounts([cache[factor] for factor in cfg.factors])
            base_returns = {}
            for factor in cfg.factors:
                base_return = compound(cache[factor].net_return)
                base_returns[factor] = base_return
                factor_expressions = expressions[expressions.factor == factor]
                for candidate_row in factor_expressions.itertuples(index=False):
                    expression = candidate_row.expression
                    if expression not in cache:
                        cache[expression] = evaluator.pnl(expression, "test")
                    gain = compound(cache[expression].net_return) - base_return
                    row = {
                        "market": market, "quarter": quarter,
                        "quarter_index": current_index, "factor": factor,
                        "candidate": candidate_row.candidate, "expression": expression,
                        "test_gain": gain,
                    }
                    completed_rows.append(row)
                    candidate_rows.append(row)

            original_return = compound(original.net_return)
            daily_output += daily_rows(market, quarter, "original", original)
            for policy, selected_map in selected_by_policy.items():
                repaired_accounts = []
                for factor in cfg.factors:
                    if factor in selected_map.index:
                        choice = selected_map.loc[factor]
                        expression = choice.expression
                        repaired_accounts.append(cache[expression])
                        decision_rows.append({
                            "policy": policy, "market": market,
                            "quarter": quarter, "factor": factor,
                            "candidate": choice.candidate, "expression": expression,
                            "changed": True, "score": choice.score,
                            "predicted_mean": choice.predicted_mean,
                            "predicted_probability": choice.predicted_probability,
                            "intensity": 1.0,
                            "complexity_nodes": 9, "complexity_depth": 5,
                            "base_factor_occurrences": 1, "condition_calls": 1,
                            "decision_quarter_index": current_index,
                            "history_max_quarter_index": history_max_index,
                            "test_gain": (
                                compound(cache[expression].net_return)
                                - base_returns[factor]
                            ),
                        })
                    else:
                        repaired_accounts.append(cache[factor])
                        decision_rows.append({
                            "policy": policy, "market": market,
                            "quarter": quarter, "factor": factor,
                            "candidate": "original", "expression": factor,
                            "changed": False, "score": 0.0,
                            "predicted_mean": 0.0,
                            "predicted_probability": 0.5, "intensity": 0.0,
                            "complexity_nodes": 1, "complexity_depth": 1,
                            "base_factor_occurrences": 1, "condition_calls": 0,
                            "decision_quarter_index": current_index,
                            "history_max_quarter_index": history_max_index,
                            "test_gain": 0.0,
                        })
                repaired = average_accounts(repaired_accounts)
                repaired_return = compound(repaired.net_return)
                daily_output += daily_rows(market, quarter, policy, repaired)
                quarterly_output.append({
                    "market": market, "quarter": quarter, "policy": policy,
                    "changed_factors": len(selected_map),
                    "original_return": original_return,
                    "policy_return": repaired_return,
                    "gain": repaired_return - original_return,
                })
                print(
                    f"stress {policy} {market} {quarter} "
                    f"gain={100*(repaired_return-original_return):+.4f}pp",
                    flush=True,
                )

        # Q1 outcomes become legal only after both market evaluations finish.
        history = pd.concat([history, pd.DataFrame(completed_rows)], ignore_index=True)

    candidates = pd.DataFrame(candidate_rows)
    decisions = pd.DataFrame(decision_rows)
    if len(candidates) != 2 * 2 * 42 * 4 or candidates.duplicated(
        ["market", "quarter", "factor", "candidate"]
    ).any():
        raise ValueError("2026 stress candidate grid is incomplete or duplicated")
    audit_stress_decisions(decisions)
    daily = pd.DataFrame(daily_output)
    quarterly = pd.DataFrame(quarterly_output)
    performance_frame = summarize_daily(
        daily, "cross_data_source_stress_test_not_fresh_confirmation"
    )
    candidates.to_csv(OUTPUT / "agent_online_2026_candidates.csv", index=False)
    decisions.to_csv(OUTPUT / "agent_online_2026_decisions.csv", index=False)
    daily.to_csv(OUTPUT / "agent_online_2026_reset_diagnostic_daily.csv", index=False)
    quarterly.to_csv(
        OUTPUT / "agent_online_2026_reset_diagnostic_quarterly.csv", index=False
    )
    performance_frame.to_csv(
        OUTPUT / "agent_online_2026_reset_diagnostic_performance.csv", index=False
    )
    policy_summary = {}
    for policy, values in quarterly.groupby("policy"):
        selected = decisions[
            (decisions.policy == policy) & decisions.changed
        ]
        policy_summary[policy] = {
            "parameters": STRESS_POLICIES[policy],
            "market_quarters": len(values),
            "winning_market_quarters": int((values.gain > 0).sum()),
            "mean_quarterly_gain_pp": float(100 * values.gain.mean()),
            "worst_quarterly_gain_pp": float(100 * values.gain.min()),
            "selected_repairs": len(selected),
            "selected_success_rate": float((selected.test_gain > 0).mean()),
            "selected_mean_gain_pp": float(100 * selected.test_gain.mean()),
        }
    summary = {
        "status": "cross_data_source_stress_test_not_fresh_confirmation",
        "policies": policy_summary,
        "causal_order": (
            "2026Q1 uses history through 2025Q4; 2026Q2 additionally uses all "
            "completed 2026Q1 candidate outcomes from both markets"
        ),
        "quarters": quarterly.to_dict(orient="records"),
    }
    (OUTPUT / "agent_online_2026_reset_diagnostic_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return run_stress_continuous(decisions, market_data, cfg)


def file_record(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    stat = path.stat()
    return {
        "path": str(path), "sha256": digest.hexdigest(),
        "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
    }


def write_manifest(period: str) -> None:
    decisions_path = OUTPUT / "agent_online_decisions.csv"
    decisions = pd.read_csv(decisions_path)
    audit_final_decisions(decisions)
    main = decisions[decisions.policy == FINAL_POLICY_NAME]
    changed = main[main.candidate != "original"]
    inputs = [
        *sorted(CONDITION_PANEL.glob("*_repair_candidate_panel_conditions.csv")),
        decisions_path, SPEC,
        AUTHOR_ROOT / "manifest.json",
        ROOT / "scripts" / "analysis" / "online_policy_agent.py",
        ROOT / "scripts" / "analysis" / "evaluate_online_policy_portfolio.py",
    ]
    if period in {"2026", "all"}:
        inputs.append(HOLDOUT_ROOT / "manifest.json")

    output_names = [
        "agent_online_decisions.csv",
        "agent_online_summary.csv",
        "agent_online_quarterly.csv",
        "agent_online_report.md",
    ]
    if period in {"development", "all"}:
        output_names += [
            "agent_online_continuous_daily.csv",
            "agent_online_continuous_quarterly.csv",
            "agent_online_continuous_factor_quarterly.csv",
            "agent_online_continuous_performance.csv",
            "agent_online_continuous_performance_delta.csv",
            "agent_online_continuous_summary.csv",
        ]
    if period in {"2026", "all"}:
        output_names += [
            "agent_online_2026_candidates.csv",
            "agent_online_2026_decisions.csv",
            "agent_online_2026_continuous_daily.csv",
            "agent_online_2026_continuous_quarterly.csv",
            "agent_online_2026_continuous_factor_quarterly.csv",
            "agent_online_2026_continuous_performance.csv",
            "agent_online_2026_continuous_performance_delta.csv",
            "agent_online_2026_continuous_summary.csv",
        ]
    outputs = [OUTPUT / name for name in output_names]
    missing_outputs = [str(path) for path in outputs if not path.exists()]
    if missing_outputs:
        raise ValueError(f"Authoritative outputs are missing: {missing_outputs}")
    input_records = [file_record(path) for path in inputs]
    output_records = [file_record(path) for path in outputs]
    identity_payload = {
        "period": period,
        "inputs": [(row["path"], row["sha256"]) for row in input_records],
        "outputs": [(row["path"], row["sha256"]) for row in output_records],
    }
    run_id = "online-" + hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    manifest = {
        "status": "development_and_cross_source_stress_not_confirmatory",
        "run_id": run_id,
        "requested_period": period,
        "final_policy": {
            "name": FINAL_POLICY_NAME,
            "candidate_library": sorted(COMMON_CONDITIONAL_CANDIDATES),
            "decay_quarters": 1.0,
            "prior_pseudo_quarters": 4.0,
            "uncertainty_penalty": 1.0,
            "repair_budget": "at most 8 of 42 factors",
            "deployment_gate": "predicted_mean > 0",
            "score_interpretation": (
                "conservative ranking score; not a calibrated confidence bound"
            ),
            "canonical_formula": "A * (1 + 0.5 * condition)",
            "complexity": {
                "repair": {
                    "nodes": 9, "depth": 5, "base_factor_occurrences": 1,
                    "condition_calls": 1,
                },
                "original": {
                    "nodes": 1, "depth": 1, "base_factor_occurrences": 1,
                    "condition_calls": 0,
                },
            },
        },
        "execution": {
            "account_replay": "continuous across calendar-quarter boundaries",
            "quarterly_position_reset": False,
            "turnover_and_transaction_costs_included": True,
            "market_combination": "daily equal weight of CSI300 and CSI500 accounts",
            "legacy_reset_outputs_are_authoritative": False,
        },
        "integrity": {
            "development_rows": len(main),
            "expected_development_rows": 2 * 16 * 42,
            "markets": int(main.market.nunique()),
            "calendar_quarters": int(main.quarter.nunique()),
            "factors": int(main.factor.nunique()),
            "selected_market_rows": len(changed),
            "maximum_repairs_in_market_quarter": int(
                changed.groupby(["market", "quarter"]).size().max()
            ),
            "all_selected_predicted_means_positive": bool(
                (changed.predicted_mean > 0).all()
            ),
            "all_decisions_use_earlier_history": bool((
                main.history_max_quarter_index < main.decision_quarter_index
            ).all()),
        },
        "inputs": input_records,
        "outputs": output_records,
    }
    (OUTPUT / "agent_online_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--period", choices=["development", "2026", "all"], default="all"
    )
    parser.add_argument(
        "--include-reset-diagnostic", action="store_true",
        help="also run the legacy quarter-reset replay (not an authoritative result)",
    )
    args = parser.parse_args()
    if args.period in {"development", "all"}:
        if args.include_reset_diagnostic:
            _, reset_quarterly, reset_performance = (
                run_development_reset_diagnostic()
            )
            print("\nLegacy quarter-reset diagnostic")
            print(reset_quarterly.groupby("policy").gain.agg(
                mean="mean", median="median", worst="min",
                wins=lambda values: int((values > 0).sum()),
            ).to_string())
            print(reset_performance.to_string(index=False))
        continuous_quarterly, continuous_performance, continuous_summary = (
            run_development_continuous()
        )
        print("\nContinuous development quarterly summary")
        print(continuous_summary.to_string(index=False))
        print("\nContinuous development performance")
        print(continuous_performance.to_string(index=False))
    if args.period in {"2026", "all"}:
        stress_quarterly, stress_performance, stress_summary = run_stress_2026()
        print("\n2026 continuous cross-source stress quarters")
        print(stress_quarterly.to_string(index=False))
        print("\n2026 cross-source stress performance")
        print(stress_performance.to_string(index=False))
        print("\n2026 cross-source stress summary")
        print(stress_summary.to_string(index=False))
    write_manifest(args.period)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
