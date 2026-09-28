#!/usr/bin/env python3
"""Build a leakage-free panel of simple repair candidates for selector research."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.config import Config
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator, daily_ic
from factor_repair.expressions import evaluate
from factor_repair.periods import sliding_periods
from factor_repair.research_data import load_research_panel


ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "configs/factor_repair_cn.json"
OUTPUT = ROOT / "plots/multiround_repair/diagnostics"
STARTS = pd.date_range("2021-01-01", "2025-10-01", freq="3MS")


def periods(start: pd.Timestamp) -> dict[str, list[str]]:
    return sliding_periods(
        start.strftime("%Y-%m-%d"), "2016-01-01", history_months=12,
        train_months=6, explore_months=6, confirm_months=3, test_months=3,
        fixed_calibration_end="2018-09-30")


def subset(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    end_time = pd.Timestamp(end)
    return frame[frame.date.between(start, end) & (frame.label_end <= end_time)].reset_index(drop=True)


def compound(values: pd.Series) -> float:
    return float(np.prod(1 + values.to_numpy(float)) - 1)


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left, right = np.asarray(left, float), np.asarray(right, float)
    if len(left) < 5 or left.std() < 1e-12 or right.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def temporal_signal_diagnostics(evaluator: Evaluator, factor: str, expression: str,
                                split: str) -> dict[str, float]:
    """Observable diagnostics for whether a repair is broad or sample-specific."""
    frame = evaluator.panel.splits[split]
    base_signal = evaluate(factor, evaluator.env(split))
    candidate_signal = evaluate(expression, evaluator.env(split))
    base_ic = daily_ic(frame, base_signal)
    candidate_ic = daily_ic(frame, candidate_signal)
    ic_gain = candidate_ic - base_ic

    base_pnl = evaluator.pnl(factor, split).net_return.to_numpy(float)
    candidate_pnl = evaluator.pnl(expression, split).net_return.to_numpy(float)
    pnl_delta = candidate_pnl - base_pnl

    dates = frame.date.drop_duplicates().reset_index(drop=True)
    signal_frame = pd.DataFrame({
        "date": frame.date,
        "base": base_signal,
        "candidate": candidate_signal,
    })
    daily_rank_correlation = signal_frame.groupby("date", sort=False).apply(
        lambda part: safe_correlation(
            part["base"].rank().to_numpy(float),
            part["candidate"].rank().to_numpy(float)),
        include_groups=False,
    ).fillna(0).to_numpy(float)

    # A repair that works only in one short block is less likely to continue.
    block_gains = []
    for indexes in np.array_split(np.arange(len(pnl_delta)), 3):
        if len(indexes):
            block_gains.append(
                compound(pd.Series(candidate_pnl[indexes]))
                - compound(pd.Series(base_pnl[indexes]))
            )

    result = {
        f"{split}_parent_rank_corr_mean": float(daily_rank_correlation.mean()),
        f"{split}_parent_rank_corr_std": float(daily_rank_correlation.std(ddof=1)),
        f"{split}_ic_gain_mean": float(ic_gain.mean()),
        f"{split}_ic_gain_std": float(ic_gain.std(ddof=1)),
        f"{split}_ic_gain_positive_fraction": float((ic_gain > 0).mean()),
        f"{split}_pnl_delta_positive_fraction": float((pnl_delta > 0).mean()),
        f"{split}_pnl_delta_concentration": float(
            np.sort(np.abs(pnl_delta))[-max(1, len(pnl_delta) // 10):].sum()
            / max(np.abs(pnl_delta).sum(), 1e-12)
        ),
        f"{split}_subblock_min_gain": float(min(block_gains)),
        f"{split}_subblock_positive_fraction": float(
            np.mean(np.asarray(block_gains) > 0)
        ),
    }

    # State robustness is measured with daily IC gain, so it does not depend on
    # a hindsight choice of a trading threshold.
    for feature in ("liquidity", "volatility", "regime"):
        state = frame.groupby("date", sort=False)[feature].mean().reindex(dates).to_numpy(float)
        high, low = state > 0, state < 0
        high_gain = float(ic_gain[high].mean()) if high.any() else 0.0
        low_gain = float(ic_gain[low].mean()) if low.any() else 0.0
        result[f"{split}_{feature}_state_min_ic_gain"] = min(high_gain, low_gain)
        result[f"{split}_{feature}_state_gap"] = abs(high_gain - low_gain)
        result[f"{split}_{feature}_state_distance"] = float(np.mean(state[-20:]))
        result[f"{split}_{feature}_state_change"] = float(
            np.mean(state[-20:]) - np.mean(state[-40:-20]) if len(state) >= 40 else 0.0
        )
        result[f"{split}_{feature}_state_persistence"] = safe_correlation(
            state[:-1], state[1:]
        )
    return result


def neighborhood_expressions(factor: str, alias: str, center: float) -> list[str]:
    """Two nearby points along A + lambda*(A3-A), used only for robustness."""
    return [
        f"({factor}) + {weight:g} * (({alias}) - ({factor}))"
        for weight in (center - 0.25, center + 0.25)
    ]


def build(market: str, expanded: bool = False, conditions: bool = False,
          max_quarters: int | None = None, forward_signals: bool = False,
          horizon_grid: bool = False, conditional_horizon: bool = False) -> Path:
    specification = json.loads(SPEC.read_text())
    values = dict(specification["config"])
    values["dynamic_conditions"] = False
    if expanded:
        values["internal_repair_operators"] = ["window3", "lag1", "mean3"]
    cfg = Config(**values)
    starts = STARTS if max_quarters is None else STARTS[:max_quarters]
    first, last = periods(starts[0]), periods(starts[-1])
    raw, provenance = load_research_panel(
        ROOT / specification["data_root"], market,
        first["calibration"][0], last["test"][1])
    prepared = Panel.from_frame(raw, cfg, provenance).frame

    calibration_frame = subset(prepared, *first["calibration"])
    calibration = Evaluator(Panel(prepared, {"calibration": calibration_frame}, {}, provenance), cfg)
    directions = {}
    for factor in cfg.factors:
        positive = calibration.economic_score(factor, "calibration")
        negative = calibration.economic_score(f"0 - {factor}", "calibration")
        directions[factor] = (
            1 if positive[cfg.risk_adjusted_metric] >= negative[cfg.risk_adjusted_metric] else -1)

    rows = []
    for quarter in starts:
        plan = periods(quarter)
        splits = {name: subset(prepared, *plan[name])
                  for name in ("train", "explore", "confirm", "test")}
        evaluator = Evaluator(Panel(prepared, splits, {}, provenance), cfg)
        evaluator.set_factor_directions(directions)
        base_by_factor = {}
        for factor in cfg.factors:
            base_by_factor[factor] = {
                name: evaluator.economic_score(factor, name)
                for name in ("train", "explore", "confirm")
            }
        context = {}
        for name in ("train", "explore", "confirm"):
            returns = [base_by_factor[f][name][cfg.return_metric] for f in cfg.factors]
            context[name] = {
                "factor_positive_fraction": float(np.mean(np.asarray(returns) > 0)),
                "factor_mean_return": float(np.mean(returns)),
                "regime_mean": float(splits[name].groupby("date").regime.mean().mean()),
            }

        for factor in cfg.factors:
            expressions = {}
            alias = f"IR_WINDOW3_{factor}"
            if alias in cfg.internal_terminal_names:
                expressions.update({
                    "window3": alias,
                    "horizon_beyond_half": f"({alias}) + 0.5 * (({alias}) - ({factor}))",
                })
            if expanded:
                lag = f"IR_LAG1_{factor}"
                mean = f"IR_MEAN3_{factor}"
                expressions.update({
                    "lag1_half": f"0.5 * ({factor}) + 0.5 * ({lag})",
                    "mean3_half": f"0.5 * ({factor}) + 0.5 * ({mean})",
                    "mean3": mean,
                })
            if conditions:
                expressions.update({
                    "liquidity_high_soft": f"({factor}) + 0.5 * ({factor}) * gt(liquidity, 0)",
                    "liquidity_low_soft": f"({factor}) + 0.5 * ({factor}) * lt(liquidity, 0)",
                    "volatility_high_soft": f"({factor}) + 0.5 * ({factor}) * gt(volatility, 0)",
                    "volatility_low_soft": f"({factor}) + 0.5 * ({factor}) * lt(volatility, 0)",
                })
            if horizon_grid and alias in cfg.internal_terminal_names:
                expressions = {
                    f"horizon_{int(weight * 100):03d}":
                        f"({factor}) + {weight:g} * (({alias}) - ({factor}))"
                    for weight in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75)
                }
            if conditional_horizon and alias in cfg.internal_terminal_names:
                expressions = {
                    f"horizon_{feature}_{side}":
                        f"({factor}) + (({alias}) - ({factor})) * "
                        f"{operator}({feature}, 0)"
                    for feature in ("liquidity", "volatility", "regime")
                    for side, operator in (("high", "gt"), ("low", "lt"))
                }
            if not expressions:
                continue
            base_test = evaluator.pnl(factor, "test").net_return
            for candidate, expression in expressions.items():
                row = {
                    "market": market,
                    "quarter": str(quarter.to_period("Q")),
                    "factor": factor,
                    "candidate": candidate,
                    "expression": expression,
                    "test_gain": compound(evaluator.pnl(expression, "test").net_return)
                                 - compound(base_test),
                }
                for name in ("train", "explore", "confirm"):
                    candidate_score = evaluator.economic_score(expression, name)
                    base_score = base_by_factor[factor][name]
                    row[f"{name}_gain"] = (candidate_score[cfg.return_metric]
                                                   - base_score[cfg.return_metric])
                    row[f"{name}_ir_gain"] = (candidate_score[cfg.risk_adjusted_metric]
                                                      - base_score[cfg.risk_adjusted_metric])
                    row[f"{name}_turnover_delta"] = (candidate_score["turnover"]
                                                              - base_score["turnover"])
                    row[f"{name}_base_return"] = base_score[cfg.return_metric]
                    for key, value in context[name].items():
                        row[f"{name}_{key}"] = value
                    if forward_signals:
                        row.update(temporal_signal_diagnostics(
                            evaluator, factor, expression, name))

                if forward_signals and candidate in {"window3", "horizon_beyond_half"}:
                    center = 1.0 if candidate == "window3" else 1.5
                    neighbor_gains = []
                    for neighbor in neighborhood_expressions(factor, alias, center):
                        for name in ("train", "explore", "confirm"):
                            score = evaluator.economic_score(neighbor, name)
                            neighbor_gains.append(
                                score[cfg.return_metric]
                                - base_by_factor[factor][name][cfg.return_metric]
                            )
                    row["neighborhood_min_gain"] = float(min(neighbor_gains))
                    row["neighborhood_mean_gain"] = float(np.mean(neighbor_gains))
                    row["neighborhood_positive_fraction"] = float(
                        np.mean(np.asarray(neighbor_gains) > 0)
                    )
                    row["neighborhood_gain_std"] = float(np.std(neighbor_gains, ddof=1))
                rows.append(row)
        print(market, quarter.to_period("Q"), len(rows), flush=True)

    result = pd.DataFrame(rows)
    gains = result[["train_gain", "explore_gain", "confirm_gain"]]
    result["pooled_gain"] = gains.sum(axis=1)
    result["minimum_gain"] = gains.min(axis=1)
    result["gain_std"] = gains.std(axis=1)
    result["positive_blocks"] = (gains > 0).sum(axis=1)
    result["recent_minus_old_gain"] = result.confirm_gain - result.train_gain
    OUTPUT.mkdir(parents=True, exist_ok=True)
    suffix = ("_expanded" if expanded else "_conditions" if conditions
              else "_forward" if forward_signals else
              "_horizon_grid" if horizon_grid else
              "_conditional_horizon" if conditional_horizon else "")
    path = OUTPUT / f"{market}_repair_candidate_panel{suffix}.csv"
    result.to_csv(path, index=False, float_format="%.10f")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["csi300", "csi500", "all"], default="all")
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--conditions", action="store_true")
    parser.add_argument("--forward-signals", action="store_true",
                        help="add parent, breadth, regime, and parameter-neighborhood diagnostics")
    parser.add_argument("--horizon-grid", action="store_true",
                        help="evaluate A + lambda*(A3-A) on a fixed seven-point grid")
    parser.add_argument("--conditional-horizon", action="store_true",
                        help="use the 3-day implementation only in one observable state")
    parser.add_argument("--max-quarters", type=int)
    args = parser.parse_args()
    markets = ["csi300", "csi500"] if args.market == "all" else [args.market]
    for market in markets:
        print(build(market, args.expanded, args.conditions, args.max_quarters,
                    args.forward_signals, args.horizon_grid, args.conditional_horizon))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
