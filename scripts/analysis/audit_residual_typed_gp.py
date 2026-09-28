#!/usr/bin/env python3
"""Reproduce robustness diagnostics for the formal residual-GP replay.

The audit reads the frozen formal outputs only.  It does not rerun search or
alter ``performance.csv``, ``daily.csv``, or ``operations.csv``.  The primary
uncertainty diagnostic resamples each country's quarterly log wealth advantage
with a four-quarter circular moving-block bootstrap.  The paper-level primary
comparison is the complete residual-GP policy against the untouched original
factor (F-A).  The frozen four-operation market-state policy remains a
mechanism ablation (F-B); legacy unprefixed columns retain that F-B meaning.
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "runs" / "residual_typed_gp"
DEFAULT_SEED = 20260928
DEFAULT_BLOCK_QUARTERS = 4
DEFAULT_BOOTSTRAP_REPLICATES = 100_000
MECHANISM_POLICIES = ("market_state", "residual_typed_gp")
PRIMARY_POLICIES = ("original", "residual_typed_gp")
ALL_POLICIES = tuple(dict.fromkeys(PRIMARY_POLICIES + MECHANISM_POLICIES))


def compound(values: np.ndarray | pd.Series) -> float:
    return float(np.prod(1 + np.asarray(values, float)) - 1)


def circular_block_bootstrap(
    values: np.ndarray,
    *,
    block_quarters: int = DEFAULT_BLOCK_QUARTERS,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return bootstrap sums from circular blocks, truncated to input length."""
    series = np.asarray(values, float)
    if series.ndim != 1 or len(series) == 0 or not np.isfinite(series).all():
        raise ValueError("bootstrap values must be one nonempty finite series")
    if isinstance(block_quarters, bool) or block_quarters < 1:
        raise ValueError("block_quarters must be a positive integer")
    if isinstance(replicates, bool) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    blocks = math.ceil(len(series) / block_quarters)
    starts = rng.integers(0, len(series), size=(replicates, blocks))
    offsets = np.arange(block_quarters)
    indices = (starts[:, :, None] + offsets) % len(series)
    samples = series[indices.reshape(replicates, -1)[:, :len(series)]]
    return samples.sum(axis=1)


def _ttest(values: pd.Series) -> tuple[float, float]:
    numbers = values.dropna().to_numpy(float)
    if len(numbers) < 2 or np.allclose(numbers, numbers[0]):
        return math.nan, math.nan
    result = stats.ttest_1samp(numbers, 0)
    return float(result.statistic), float(result.pvalue)


def quarter_diagnostics(
    quarterly: pd.DataFrame,
    operations: pd.DataFrame,
) -> pd.DataFrame:
    required_quarterly = {
        "country", "policy", "quarter", "return_", "market_state_return",
        "gain_vs_market_state", "original_return", "gain",
    }
    required_operations = {
        "country", "quarter", "improved", "selected_mode",
        "selected_intensity", "selected_nodes", "selected_depth",
        "selected_relative_program_id", "selected_raw_predicted_gain",
        "selected_lower_bound_score", "selected_adjusted_score",
        "selected_win_rate", "decision_quarter_index",
    }
    if missing := required_quarterly.difference(quarterly.columns):
        raise ValueError(f"quarterly.csv is missing {sorted(missing)}")
    if missing := required_operations.difference(operations.columns):
        raise ValueError(f"operations.csv is missing {sorted(missing)}")
    selected = quarterly[quarterly.policy == "residual_typed_gp"].copy()
    if selected.empty:
        raise ValueError("quarterly.csv contains no residual_typed_gp rows")
    if selected.duplicated(["country", "quarter"]).any() \
            or operations.duplicated(["country", "quarter"]).any():
        raise ValueError("country-quarter rows must be unique")
    result = selected.merge(
        operations[list(required_operations)],
        on=["country", "quarter"], validate="one_to_one",
    )
    if len(result) != len(operations):
        raise ValueError("quarterly and operation country-quarters differ")
    if (result[["return_", "original_return", "market_state_return"]]
            <= -1).any().any():
        raise ValueError("quarter returns must be greater than -1")
    result["log_relative_contribution"] = (
        np.log1p(result.return_) - np.log1p(result.market_state_return)
    )
    result["gain_vs_original"] = result.return_ - result.original_return
    if not np.allclose(result.gain_vs_original, result.gain):
        raise ValueError("quarterly gain is inconsistent with return_ - original_return")
    result["primary_log_relative_contribution"] = (
        np.log1p(result.return_) - np.log1p(result.original_return)
    )
    result = result.sort_values(
        ["country", "decision_quarter_index"]).reset_index(drop=True)
    result["cumulative_log_relative"] = result.groupby(
        "country").log_relative_contribution.cumsum()
    result["cumulative_relative_wealth_gain"] = np.expm1(
        result.cumulative_log_relative)
    result["primary_cumulative_log_relative"] = result.groupby(
        "country").primary_log_relative_contribution.cumsum()
    result["primary_cumulative_relative_wealth_gain"] = np.expm1(
        result.primary_cumulative_log_relative)
    result["primary_baseline_policy"] = "original"
    result["mechanism_baseline_policy"] = "market_state"
    result["primary_comparison"] = "residual_typed_gp_minus_original"
    result["mechanism_comparison"] = (
        "residual_typed_gp_minus_market_state")
    return result[[
        "country", "quarter", "return_", "original_return",
        "gain_vs_original", "primary_log_relative_contribution",
        "primary_cumulative_log_relative",
        "primary_cumulative_relative_wealth_gain",
        "primary_baseline_policy", "mechanism_baseline_policy",
        "primary_comparison", "mechanism_comparison",
        "market_state_return",
        "gain_vs_market_state", "log_relative_contribution",
        "cumulative_log_relative", "cumulative_relative_wealth_gain",
        "improved", "selected_mode", "selected_intensity", "selected_nodes",
        "selected_depth", "selected_relative_program_id",
        "selected_raw_predicted_gain", "selected_lower_bound_score",
        "selected_adjusted_score", "selected_win_rate",
    ]]


def country_robustness(
    quarters: pd.DataFrame,
    *,
    seed: int = DEFAULT_SEED,
    block_quarters: int = DEFAULT_BLOCK_QUARTERS,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
) -> pd.DataFrame:
    required = {
        "country", "quarter", "return_", "original_return",
        "gain_vs_original", "primary_log_relative_contribution",
        "market_state_return", "gain_vs_market_state",
        "log_relative_contribution", "improved",
    }
    if missing := required.difference(quarters.columns):
        raise ValueError(f"quarter diagnostics are missing {sorted(missing)}")
    rng = np.random.default_rng(seed)
    rows = []
    # Explicit order makes the fixed-seed result stable even if CSV row order
    # changes.  Unexpected additional countries follow alphabetically.
    observed = list(dict.fromkeys(quarters.country))
    countries = [item for item in ("china", "us") if item in observed]
    countries += sorted(set(observed).difference(countries))
    for country in countries:
        values = quarters[quarters.country == country].reset_index(drop=True)
        if values.empty:
            continue
        log_relative = values.log_relative_contribution.to_numpy(float)
        # Reuse the exact same sampled blocks for F-A and F-B.  Saving the RNG
        # state also keeps every legacy F-B bootstrap draw unchanged.
        paired_state = copy.deepcopy(rng.bit_generator.state)
        bootstrap_sums = circular_block_bootstrap(
            log_relative, block_quarters=block_quarters,
            replicates=replicates, rng=rng)
        bootstrap_relative = np.expm1(bootstrap_sums)
        primary_log_relative = (
            values.primary_log_relative_contribution.to_numpy(float))
        primary_rng = np.random.default_rng()
        primary_rng.bit_generator.state = paired_state
        primary_bootstrap_sums = circular_block_bootstrap(
            primary_log_relative, block_quarters=block_quarters,
            replicates=replicates, rng=primary_rng)
        primary_bootstrap_relative = np.expm1(primary_bootstrap_sums)
        active = values[values.improved.astype(bool)]
        best = values.loc[values.log_relative_contribution.idxmax()]
        primary_best = values.loc[
            values.primary_log_relative_contribution.idxmax()]
        total_log = float(log_relative.sum())
        primary_total_log = float(primary_log_relative.sum())
        first, second = np.array_split(log_relative, 2)
        primary_first, primary_second = np.array_split(
            primary_log_relative, 2)
        all_t, all_p = _ttest(values.gain_vs_market_state)
        active_t, active_p = _ttest(active.gain_vs_market_state)
        primary_all_t, primary_all_p = _ttest(values.gain_vs_original)
        primary_active_t, primary_active_p = _ttest(
            active.gain_vs_original)
        rows.append({
            "country": country,
            "primary_baseline_policy": "original",
            "mechanism_baseline_policy": "market_state",
            "primary_comparison": "residual_typed_gp_minus_original",
            "mechanism_comparison": "residual_typed_gp_minus_market_state",
            "legacy_unprefixed_comparison": "residual_typed_gp_minus_market_state",
            "period_start": values.quarter.iloc[0],
            "period_end": values.quarter.iloc[-1],
            "quarters": len(values),
            "active_quarters": len(active),
            "active_positive_quarters": int(
                (active.gain_vs_market_state > 0).sum()),
            "all_positive_quarters": int(
                (values.gain_vs_market_state > 0).sum()),
            "primary_active_positive_quarters": int(
                (active.gain_vs_original > 0).sum()),
            "primary_all_positive_quarters": int(
                (values.gain_vs_original > 0).sum()),
            "residual_total_return": compound(values.return_),
            "original_total_return": compound(values.original_return),
            "market_state_total_return": compound(
                values.market_state_return),
            "total_return_delta": (
                compound(values.return_)
                - compound(values.market_state_return)),
            "primary_total_return_delta": (
                compound(values.return_)
                - compound(values.original_return)),
            "log_relative_total": total_log,
            "relative_wealth_gain": float(np.expm1(total_log)),
            "primary_log_relative_total": primary_total_log,
            "primary_relative_wealth_gain": float(
                np.expm1(primary_total_log)),
            "quarter_gain_mean": float(values.gain_vs_market_state.mean()),
            "quarter_gain_median": float(values.gain_vs_market_state.median()),
            "quarter_gain_t_stat": all_t,
            "quarter_gain_t_pvalue": all_p,
            "active_gain_mean": float(active.gain_vs_market_state.mean()),
            "active_gain_median": float(active.gain_vs_market_state.median()),
            "active_gain_t_stat": active_t,
            "active_gain_t_pvalue": active_p,
            "primary_quarter_gain_mean": float(
                values.gain_vs_original.mean()),
            "primary_quarter_gain_median": float(
                values.gain_vs_original.median()),
            "primary_quarter_gain_t_stat": primary_all_t,
            "primary_quarter_gain_t_pvalue": primary_all_p,
            "primary_active_gain_mean": float(
                active.gain_vs_original.mean()),
            "primary_active_gain_median": float(
                active.gain_vs_original.median()),
            "primary_active_gain_t_stat": primary_active_t,
            "primary_active_gain_t_pvalue": primary_active_p,
            "best_quarter": best.quarter,
            "best_quarter_gain": float(best.gain_vs_market_state),
            "best_log_relative_contribution": float(
                best.log_relative_contribution),
            "best_share_of_net_log_gain": (
                float(best.log_relative_contribution / total_log)
                if total_log != 0 else math.nan),
            "relative_wealth_gain_excluding_best_quarter_contribution": (
                float(np.expm1(
                    total_log - best.log_relative_contribution))),
            "primary_best_quarter": primary_best.quarter,
            "primary_best_quarter_gain": float(
                primary_best.gain_vs_original),
            "primary_best_log_relative_contribution": float(
                primary_best.primary_log_relative_contribution),
            "primary_best_share_of_net_log_gain": (
                float(primary_best.primary_log_relative_contribution
                      / primary_total_log)
                if primary_total_log != 0 else math.nan),
            "primary_relative_wealth_gain_excluding_best_quarter_contribution": (
                float(np.expm1(
                    primary_total_log
                    - primary_best.primary_log_relative_contribution))),
            "first_half_relative_wealth_gain": float(
                np.expm1(first.sum())),
            "second_half_relative_wealth_gain": float(
                np.expm1(second.sum())),
            "primary_first_half_relative_wealth_gain": float(
                np.expm1(primary_first.sum())),
            "primary_second_half_relative_wealth_gain": float(
                np.expm1(primary_second.sum())),
            "bootstrap_method": "circular_moving_block_quarterly_log_relative",
            "bootstrap_metric": "expm1(sum(resampled_log_relative))",
            "primary_bootstrap_method": (
                "circular_moving_block_quarterly_log_relative"),
            "primary_bootstrap_metric": (
                "expm1(sum(resampled_primary_log_relative))"),
            "bootstrap_seed": seed,
            "bootstrap_replicates": replicates,
            "bootstrap_block_quarters": block_quarters,
            "bootstrap_ci_lower_2_5": float(
                np.quantile(bootstrap_relative, 0.025)),
            "bootstrap_median": float(
                np.quantile(bootstrap_relative, 0.5)),
            "bootstrap_ci_upper_97_5": float(
                np.quantile(bootstrap_relative, 0.975)),
            "bootstrap_probability_positive": float(
                (bootstrap_sums > 0).mean()),
            "primary_bootstrap_ci_lower_2_5": float(
                np.quantile(primary_bootstrap_relative, 0.025)),
            "primary_bootstrap_median": float(
                np.quantile(primary_bootstrap_relative, 0.5)),
            "primary_bootstrap_ci_upper_97_5": float(
                np.quantile(primary_bootstrap_relative, 0.975)),
            "primary_bootstrap_probability_positive": float(
                (primary_bootstrap_sums > 0).mean()),
            "scope": "descriptive_development_replay_not_confirmatory",
        })
    return pd.DataFrame(rows)


def _performance(frame: pd.DataFrame) -> dict[str, float]:
    values = frame.sort_values("date")
    net = values.net_return.to_numpy(float)
    benchmark = values.benchmark_return.to_numpy(float)
    excess = net - benchmark
    wealth = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    net_vol = float(net.std(ddof=1))
    excess_vol = float(excess.std(ddof=1))
    return {
        "total_return": float(wealth[-1] - 1),
        "annual_return": float(wealth[-1] ** (252 / len(net)) - 1),
        "sharpe": float(net.mean() / net_vol * np.sqrt(252)),
        "information_ratio": float(
            excess.mean() / excess_vol * np.sqrt(252)),
        "max_drawdown": float(np.max(1 - wealth / peak)),
        "mean_daily_turnover": float(values.turnover.mean()),
        "total_cost": float(values.cost.sum()),
    }


def universe_robustness(daily: pd.DataFrame) -> pd.DataFrame:
    required = {
        "country", "market", "date", "policy", "net_return",
        "benchmark_return", "turnover", "cost",
    }
    if missing := required.difference(daily.columns):
        raise ValueError(f"daily.csv is missing {sorted(missing)}")
    selected = daily[daily.policy.isin(ALL_POLICIES)].copy()
    rows = []
    for (country, market), values in selected.groupby(
            ["country", "market"], sort=True):
        policies = set(values.policy)
        if policies != set(ALL_POLICIES):
            raise ValueError(f"{country}/{market} is missing a comparison policy")
        if values.duplicated(["date", "policy"]).any():
            raise ValueError(f"{country}/{market} has duplicate daily policy rows")
        base = _performance(values[values.policy == "market_state"])
        original = _performance(values[values.policy == "original"])
        residual = _performance(
            values[values.policy == "residual_typed_gp"])
        row = {
            "country": country,
            "market": market,
            "period_start": values.date.min(),
            "period_end": values.date.max(),
            "trading_days": values.date.nunique(),
            "primary_baseline_policy": "original",
            "mechanism_baseline_policy": "market_state",
            "primary_comparison": "residual_typed_gp_minus_original",
            "mechanism_comparison": "residual_typed_gp_minus_market_state",
            "legacy_delta_comparison": "residual_typed_gp_minus_market_state",
        }
        for name, value in base.items():
            row[f"market_state_{name}"] = value
        for name, value in original.items():
            row[f"original_{name}"] = value
        for name, value in residual.items():
            row[f"residual_{name}"] = value
            row[f"delta_{name}"] = value - base[name]
            row[f"mechanism_delta_{name}"] = value - base[name]
            row[f"primary_delta_{name}"] = value - original[name]
        rows.append(row)
    return pd.DataFrame(rows)


def run_audit(
    run_root: Path,
    *,
    seed: int = DEFAULT_SEED,
    block_quarters: int = DEFAULT_BLOCK_QUARTERS,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    quarterly = pd.read_csv(run_root / "quarterly.csv")
    operations = pd.read_csv(run_root / "operations.csv")
    daily = pd.read_csv(run_root / "daily.csv")
    quarter_frame = quarter_diagnostics(quarterly, operations)
    robustness = country_robustness(
        quarter_frame, seed=seed, block_quarters=block_quarters,
        replicates=replicates)
    universes = universe_robustness(daily)
    return robustness, universes, quarter_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--block-quarters", type=int,
                        default=DEFAULT_BLOCK_QUARTERS)
    parser.add_argument("--bootstrap-replicates", type=int,
                        default=DEFAULT_BOOTSTRAP_REPLICATES)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    robustness, universes, quarters = run_audit(
        args.run_root, seed=args.seed,
        block_quarters=args.block_quarters,
        replicates=args.bootstrap_replicates)
    outputs = {
        "robustness.csv": robustness,
        "universe_robustness.csv": universes,
        "quarter_robustness.csv": quarters,
    }
    for name, frame in outputs.items():
        frame.to_csv(args.run_root / name, index=False, float_format="%.12g")
    print(robustness.to_string(index=False))
    for name in outputs:
        print(args.run_root / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
