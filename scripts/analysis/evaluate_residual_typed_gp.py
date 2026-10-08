#!/usr/bin/env python3
"""Causal replay of protected residual typed GP in China and the US.

The frozen market-state formula is always present::

    R0 = A * (1 + 0.5 * C0)

GP can only append ``(1 + c*G)`` where ``G`` is ``C0`` or ``AND(C0,H)``.
Programs are relative and rebind to each historical quarter's protected C0.
The latest three completed, settled quarter prefixes provide paired labels.
A residual is deployed only when at least two labels are positive, their mean
minus 0.5 standard error is positive, and the raw mean is at least 10bp.

Formula construction resets from the original factor every quarter.  Only the
real holdings and cash state of the selected online policy cross quarter
boundaries.  Candidate and protected branches always start from the same saved
pre-trade state.  The complete online path is independently replayed once at
the end and must match day by day.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from factor_repair.execution import (  # noqa: E402
    average_long_only_portfolios,
    long_only_portfolio,
)
from factor_repair.expressions import evaluate  # noqa: E402
from gp_repair.market_operator_gp import OperatorFitness  # noqa: E402
from gp_repair.residual_typed_gp import (  # noqa: E402
    ProtectedResidualTypedGP,
    ResidualRepairProgram,
    ResidualSearchResult,
    ResidualTypedGPConfig,
    ResidualTypedSpace,
)
from gp_repair.typed_repair_gp import GateAtom  # noqa: E402
from scripts.analysis.evaluate_online_policy_portfolio import (  # noqa: E402
    average_accounts,
    continuous_accounts,
    daily_rows,
)
from scripts.analysis.evaluate_typed_repair_gp import (  # noqa: E402
    ACCOUNT_COLUMNS,
    BASELINE_ROOT,
    add_market_state_comparisons,
    clone_state,
    country_equal_weight_return,
    digest_text,
    file_sha256,
    legacy_operator,
    prepare_country,
    protected_operations,
    protected_program,
    quarter_index,
    save_common_prefix_snapshot,
    stable_json,
    verify_protected_reference,
    view_for,
    write_frame,
)
from scripts.analysis.evaluate_market_specific_operations import summarize  # noqa: E402


DEFAULT_OUTPUT = ROOT / "runs" / "residual_typed_gp"
SMOKE_OUTPUT = ROOT / "runs" / "residual_typed_gp_smoke"
POLICIES = ("original", "market_state", "residual_typed_gp")
RECENT_QUARTERS = 3
SE_PENALTY = 0.5
MIN_RAW_PREDICTED_GAIN = 0.001
MIN_WIN_RATE = 2 / 3


def protected_atom(candidate: str) -> GateAtom | None:
    program = protected_program(candidate)
    if program is None:
        return None
    if not isinstance(program.condition, GateAtom):
        raise AssertionError("protected policy is not one simple condition")
    return program.condition


def residual_expression(
    program: ResidualRepairProgram,
    incumbent: GateAtom,
    factor: str,
) -> str:
    result = program.compile(incumbent, factor)
    if result.count(factor) != 1:
        raise AssertionError("residual formula does not contain the factor once")
    protected = ResidualRepairProgram.identity().compile(incumbent, factor)
    if program.mode != "identity" and protected not in result:
        raise AssertionError("residual formula lost its protected base")
    return result


def relative_program_key(program: ResidualRepairProgram) -> str:
    return stable_json(program.canonical_key)


def relative_program_id(program: ResidualRepairProgram) -> str:
    if program.mode == "identity":
        return "protected_residual_identity"
    return "residual_" + digest_text(relative_program_key(program))[:12]


class RelativePairedReplayCache:
    """Paired settled-prefix labels with historical C0 rebinding."""

    def __init__(
        self,
        country: str,
        inputs: dict,
        prepared: dict,
        operations: pd.DataFrame,
        snapshots: dict[tuple[str, str, str], dict | None],
        snapshot_hashes: dict[str, str],
        use_batched_execution: bool = True,
    ):
        self.country = country
        self.inputs = inputs
        self.prepared = prepared
        self.operations = operations.set_index("quarter")
        self.snapshots = snapshots
        self.snapshot_hashes = snapshot_hashes
        self.use_batched_execution = use_batched_execution
        self.records: dict[tuple[str, str], dict[str, Any]] = {}
        self.programs: dict[tuple[str, str], ResidualRepairProgram] = {}
        self.baseline_returns: dict[str, float] = {}

    def historical_incumbent(self, quarter: str) -> GateAtom:
        candidate = str(self.operations.loc[quarter, "candidate"])
        incumbent = protected_atom(candidate)
        if incumbent is None:
            raise ValueError(
                f"historical protected policy has no condition in {quarter}")
        return incumbent

    def _aggregate_return(
        self, quarter: str, program: ResidualRepairProgram,
    ) -> float:
        if not self.use_batched_execution:
            return self._aggregate_return_reference(quarter, program)
        market_daily_returns = []
        cfg = self.inputs["config"]
        incumbent = self.historical_incumbent(quarter)
        for market in self.inputs["markets"]:
            data = self.prepared[market]
            view = view_for(data, quarter)
            environment = {
                name: values[view.settled_mask]
                for name, values in data["environment"].items()
            }
            signals, states = [], []
            for factor in cfg.factors:
                formula = residual_expression(program, incumbent, factor)
                signals.append(evaluate(formula, environment))
                states.append(clone_state(
                    self.snapshots[(quarter, market, factor)]))
            account = average_long_only_portfolios(
                view.settled_frame, np.asarray(signals), cfg,
                initial_states=states)
            market_daily_returns.append(account.net_return)
        return country_equal_weight_return(market_daily_returns)

    def _aggregate_return_reference(
        self, quarter: str, program: ResidualRepairProgram,
    ) -> float:
        market_daily_returns = []
        cfg = self.inputs["config"]
        incumbent = self.historical_incumbent(quarter)
        for market in self.inputs["markets"]:
            data = self.prepared[market]
            view = view_for(data, quarter)
            environment = {
                name: values[view.settled_mask]
                for name, values in data["environment"].items()
            }
            accounts = []
            for factor in cfg.factors:
                formula = residual_expression(program, incumbent, factor)
                signal = evaluate(formula, environment)
                state = clone_state(self.snapshots[(quarter, market, factor)])
                accounts.append(long_only_portfolio(
                    view.settled_frame, signal, cfg, initial_state=state))
            market_daily_returns.append(average_accounts(accounts).net_return)
        return country_equal_weight_return(market_daily_returns)

    def baseline_return(self, quarter: str) -> float:
        if quarter not in self.baseline_returns:
            self.baseline_returns[quarter] = self._aggregate_return(
                quarter, ResidualRepairProgram.identity())
        return self.baseline_returns[quarter]

    def paired_delta(
        self,
        program: ResidualRepairProgram,
        historical_quarter: str,
        requested_for: str,
    ) -> dict[str, Any]:
        if quarter_index(historical_quarter) >= quarter_index(requested_for):
            raise AssertionError("current/future quarter requested as a label")
        key = (historical_quarter, relative_program_key(program))
        if key not in self.records:
            self.programs[key] = program
            protected_return = self.baseline_return(historical_quarter)
            candidate_return = self._aggregate_return(historical_quarter, program)
            incumbent = self.historical_incumbent(historical_quarter)
            view_labels = [
                view_for(self.prepared[market], historical_quarter)
                .max_settled_label_end
                for market in self.inputs["markets"]
            ]
            self.records[key] = {
                "country": self.country,
                "historical_quarter": historical_quarter,
                "relative_program_id": relative_program_id(program),
                "relative_program_key": relative_program_key(program),
                "relative_mode": program.mode,
                "relative_intensity": program.intensity,
                "relative_companion": (
                    None if program.companion is None
                    else stable_json(program.companion.canonical_key)),
                "historical_protected_condition": stable_json(
                    incumbent.canonical_key),
                "historically_bound_expression_template": (
                    program.compile(incumbent, "A")),
                "candidate_return": candidate_return,
                "protected_return": protected_return,
                "paired_delta": candidate_return - protected_return,
                "max_training_label_end": str(max(view_labels).date()),
                "quarter_end": str(
                    pd.Period(historical_quarter, freq="Q")
                    .end_time.normalize().date()),
                "snapshot_sha256": self.snapshot_hashes[historical_quarter],
                "program_semantics": (
                    "relative_program_rebound_to_historical_protected_C0"),
                "first_requested_for": requested_for,
                "last_requested_for": requested_for,
                "request_count": 1,
            }
        else:
            self.records[key]["last_requested_for"] = requested_for
            self.records[key]["request_count"] += 1
        return self.records[key]

    def spot_audit(self, tolerance: float = 1e-12) -> dict[str, Any]:
        if not self.records:
            return {
                "country": self.country,
                "status": "skipped_no_counterfactual_labels",
                "tolerance": tolerance,
            }
        key = sorted(self.records)[0]
        record = self.records[key]
        quarter = key[0]
        program = self.programs[key]
        candidate_return = self._aggregate_return_reference(quarter, program)
        protected_return = self._aggregate_return_reference(
            quarter, ResidualRepairProgram.identity())
        errors = {
            "candidate_return": abs(
                candidate_return - record["candidate_return"]),
            "protected_return": abs(
                protected_return - record["protected_return"]),
            "paired_delta": abs(
                candidate_return - protected_return - record["paired_delta"]),
        }
        if max(errors.values()) > tolerance:
            raise AssertionError(
                f"batched residual cache audit failed: {errors}")
        return {
            "country": self.country,
            "status": "passed",
            "historical_quarter": quarter,
            "relative_program_id": record["relative_program_id"],
            "tolerance": tolerance,
            **{f"absolute_error_{name}": value
               for name, value in errors.items()},
        }

    def frame(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame()
        return pd.DataFrame(self.records.values()).sort_values(
            ["historical_quarter", "relative_program_id"])


def recent_residual_fitness_evaluator(
    cache: RelativePairedReplayCache,
    current_quarter: str,
    completed_quarters: list[str],
):
    history = completed_quarters[-RECENT_QUARTERS:]
    if len(history) != RECENT_QUARTERS:
        raise ValueError("residual fitness requires exactly three quarters")
    if any(quarter_index(item) >= quarter_index(current_quarter)
           for item in history):
        raise AssertionError("fitness window contains current/future quarter")

    def evaluator(program: ResidualRepairProgram) -> OperatorFitness:
        if program.mode == "identity":
            return OperatorFitness(0.0, {
                "protected_control": True,
                "recent_quarters": list(history),
                "recent_mean_paired_delta": 0.0,
                "recent_standard_error": 0.0,
                "win_rate": 0.0,
                "se_penalty": SE_PENALTY,
                "max_training_quarter_index": max(map(quarter_index, history)),
                "decision_quarter_index": quarter_index(current_quarter),
            })
        # An identity protected quarter has no C0 to bind. The residual also
        # stays identity there, so its paired incremental return is exactly 0.
        records = [
            {"paired_delta": 0.0}
            if protected_atom(str(cache.operations.loc[quarter, "candidate"])) is None
            else cache.paired_delta(program, quarter, current_quarter)
            for quarter in history
        ]
        deltas = np.asarray([row["paired_delta"] for row in records], float)
        standard_error = float(deltas.std(ddof=1) / math.sqrt(len(deltas)))
        mean = float(deltas.mean())
        win_rate = float((deltas > 0).mean())
        return OperatorFitness(mean - SE_PENALTY * standard_error, {
            "recent_quarters": list(history),
            "recent_mean_paired_delta": mean,
            "recent_standard_error": standard_error,
            "win_rate": win_rate,
            "positive_quarters": int((deltas > 0).sum()),
            "worst_paired_delta": float(deltas.min()),
            "se_penalty": SE_PENALTY,
            "minimum_raw_predicted_gain": MIN_RAW_PREDICTED_GAIN,
            "minimum_win_rate": MIN_WIN_RATE,
            "max_training_quarter_index": max(map(quarter_index, history)),
            "decision_quarter_index": quarter_index(current_quarter),
        })

    return evaluator, history


def fallback_result(reason: str, space: ResidualTypedSpace,
                    incumbent: GateAtom | None) -> ResidualSearchResult:
    return ResidualSearchResult(
        space.identity(), None, False, reason,
        0 if incumbent is None else space.reachable_program_count(incumbent),
        0, (), ())


def run_country_online(
    country: str,
    inputs: dict,
    prepared: dict,
    operations: pd.DataFrame,
    output: Path,
    space: ResidualTypedSpace,
    config: ResidualTypedGPConfig,
    use_batched_execution: bool = True,
) -> dict[str, pd.DataFrame]:
    cfg = inputs["config"]
    actual_states: dict[tuple[str, str], dict | None] = {
        (market, factor): None
        for market in inputs["markets"] for factor in cfg.factors
    }
    snapshots: dict[tuple[str, str, str], dict | None] = {}
    snapshot_hashes: dict[str, str] = {}
    snapshot_rows, operation_rows, decision_rows = [], [], []
    log_rows, daily_parts, program_rows = [], [], []
    completed_quarters: list[str] = []
    cache = RelativePairedReplayCache(
        country, inputs, prepared, operations, snapshots, snapshot_hashes,
        use_batched_execution=use_batched_execution)

    for operation in operations.itertuples(index=False):
        quarter = str(operation.quarter)
        if completed_quarters and quarter_index(quarter) != \
                quarter_index(completed_quarters[-1]) + 1:
            raise AssertionError("online quarters are not contiguous")
        for (market, factor), state in actual_states.items():
            snapshots[(quarter, market, factor)] = clone_state(state)
        snapshot = save_common_prefix_snapshot(
            output, country, quarter, actual_states)
        snapshot_rows.append(snapshot)
        snapshot_hashes[quarter] = snapshot["sha256"]

        incumbent = protected_atom(str(operation.candidate))
        if incumbent is None:
            result = fallback_result(
                "protected_policy_selected_original", space, None)
            history_used: list[str] = []
        elif len(completed_quarters) < RECENT_QUARTERS:
            result = fallback_result(
                "insufficient_completed_history", space, incumbent)
            history_used = list(completed_quarters)
        else:
            evaluator, history_used = recent_residual_fitness_evaluator(
                cache, quarter, completed_quarters)
            seed = (config.seed + quarter_index(quarter)
                    + (0 if country == "china" else 1_000_003))
            result = ProtectedResidualTypedGP(
                replace(config, seed=seed), space).search(incumbent, evaluator)
        selected = result.selected
        if not result.improved and selected.mode != "identity":
            raise AssertionError("failed residual decision did not use identity")
        bound_complexity = (
            {"nodes": 1, "depth": 1}
            if incumbent is None
            else selected.compiled_complexity(incumbent)
        )

        operation_rows.append({
            "country": country,
            "quarter": quarter,
            "protected_candidate": operation.candidate,
            "protected_condition": (
                None if incumbent is None
                else stable_json(incumbent.canonical_key)),
            "selected_relative_program_id": relative_program_id(selected),
            "selected_relative_program_key": relative_program_key(selected),
            "selected_mode": selected.mode,
            "selected_intensity": selected.intensity,
            "selected_companion": (
                None if selected.companion is None
                else stable_json(selected.companion.canonical_key)),
            "selected_expression_template": (
                "A" if incumbent is None
                else selected.compile(incumbent, "A")),
            "selected_nodes": bound_complexity["nodes"],
            "selected_depth": bound_complexity["depth"],
            "selected_lineage": stable_json(list(selected.lineage)),
            "improved": result.improved,
            "fallback_reason": result.fallback_reason,
            "selected_lower_bound_score": (
                np.nan if result.selected_score is None
                else result.selected_score.raw.objective),
            "selected_adjusted_score": (
                np.nan if result.selected_score is None
                else result.selected_score.adjusted_objective),
            "selected_raw_predicted_gain": (
                np.nan if result.selected_score is None
                else result.selected_score.raw.metrics.get(
                    "recent_mean_paired_delta", np.nan)),
            "selected_win_rate": (
                np.nan if result.selected_score is None
                else result.selected_score.raw.metrics.get("win_rate", np.nan)),
            "history_quarters": stable_json(history_used),
            "history_count": len(history_used),
            "max_training_quarter_index": (
                np.nan if not history_used
                else max(map(quarter_index, history_used))),
            "decision_quarter_index": quarter_index(quarter),
            "attempted_unique_programs": result.attempted_unique_count,
            "reachable_programs": result.reachable_programs,
            "snapshot_sha256": snapshot_hashes[quarter],
        })
        for item in result.generations:
            log_rows.append({
                "country": country, "quarter": quarter,
                "record_type": "generation", "generation": item.generation,
                "payload": stable_json(item.as_dict()),
            })
        for item in result.evaluations:
            item_complexity = item.program.compiled_complexity(incumbent)
            log_rows.append({
                "country": country, "quarter": quarter,
                "record_type": "evaluation", "generation": item.generation,
                "payload": stable_json(item.as_dict()),
            })
            program_rows.append({
                "relative_program_id": relative_program_id(item.program),
                "relative_program_key": relative_program_key(item.program),
                "mode": item.program.mode,
                "intensity": item.program.intensity,
                "companion": (
                    None if item.program.companion is None
                    else stable_json(item.program.companion.canonical_key)),
                "nodes_when_bound": item_complexity["nodes"],
                "depth_when_bound": item_complexity["depth"],
                "source": item.program.source,
                "lineage": stable_json(list(item.program.lineage)),
                "semantics": "relative_to_each_quarter_protected_C0",
            })

        for market in inputs["markets"]:
            data = prepared[market]
            view = view_for(data, quarter)
            environment = {
                name: values[view.full_mask]
                for name, values in data["environment"].items()
            }
            factors = list(cfg.factors)
            formulas = [
                factor if incumbent is None
                else residual_expression(selected, incumbent, factor)
                for factor in factors
            ]
            signals = [evaluate(formula, environment) for formula in formulas]
            initial_states = [
                clone_state(actual_states[(market, factor)])
                for factor in factors
            ]
            if use_batched_execution:
                account = average_long_only_portfolios(
                    view.full_frame, np.asarray(signals), cfg,
                    initial_states=initial_states,
                    return_terminal_states=True)
                terminal_states = account.attrs["terminal_states"]
            else:
                factor_accounts = [
                    long_only_portfolio(
                        view.full_frame, signal, cfg, initial_state=state)
                    for signal, state in zip(signals, initial_states)
                ]
                account = average_accounts(factor_accounts)
                terminal_states = [
                    item.attrs["terminal_state"] for item in factor_accounts]
            for index, factor in enumerate(factors):
                actual_states[(market, factor)] = clone_state(
                    terminal_states[index])
                decision_rows.extend((
                    {
                        "country": country, "policy": "market_state",
                        "market": market, "quarter": quarter,
                        "factor": factor,
                        "candidate": str(operation.candidate),
                        "expression": legacy_operator(
                            str(operation.candidate)).expression(factor),
                    },
                    {
                        "country": country, "policy": "residual_typed_gp",
                        "market": market, "quarter": quarter,
                        "factor": factor,
                        "candidate": relative_program_id(selected),
                        "expression": formulas[index],
                    },
                ))
            daily = pd.DataFrame(daily_rows(
                market, quarter, "residual_typed_gp",
                account[list(ACCOUNT_COLUMNS)]))
            daily["country"] = country
            daily_parts.append(daily)

        # The current quarter becomes training history only after the decision
        # and its full online state transition are complete.
        completed_quarters.append(quarter)
        cache.frame().to_csv(
            output / f"{country}_relative_paired_delta_cache.csv",
            index=False, float_format="%.12g")
        print(
            f"residual GP {country}/{quarter}: {operation.candidate} -> "
            f"{relative_program_id(selected)}; "
            f"evaluated={result.attempted_unique_count}",
            flush=True,
        )

    operations_frame = pd.DataFrame(operation_rows)
    if not operations_frame.empty:
        leakage = operations_frame[
            operations_frame.max_training_quarter_index.fillna(-np.inf)
            >= operations_frame.decision_quarter_index
        ]
        if len(leakage):
            raise AssertionError("a residual decision used current/future data")
    return {
        "operations": operations_frame,
        "decisions": pd.DataFrame(decision_rows),
        "logs": pd.DataFrame(log_rows),
        "online_daily": pd.concat(daily_parts, ignore_index=True),
        "paired_cache": cache.frame(),
        "paired_spot_audit": pd.DataFrame([cache.spot_audit()]),
        "snapshots": pd.DataFrame(snapshot_rows),
        "programs": (
            pd.DataFrame(program_rows).drop_duplicates("relative_program_id")
            if program_rows else pd.DataFrame()),
    }


def independent_replay(
    countries: dict[str, tuple[dict, dict]],
    decisions: pd.DataFrame,
) -> pd.DataFrame:
    parts = []
    for country, (inputs, prepared) in countries.items():
        country_decisions = decisions[decisions.country == country]
        quarters = sorted(country_decisions.quarter.unique())
        for market in inputs["markets"]:
            frame = prepared[market]["frame"]
            selected = frame[
                frame.date.dt.to_period("Q").astype(str).isin(quarters)
            ].reset_index(drop=True)
            daily, _ = continuous_accounts(
                selected, inputs["config"], prepared[market]["directions"],
                country_decisions, market, list(POLICIES))
            daily["country"] = country
            parts.append(daily)
    return pd.concat(parts, ignore_index=True)


def run_country_job(
    country: str,
    operations: pd.DataFrame,
    output: Path,
    space: ResidualTypedSpace,
    config: ResidualTypedGPConfig,
    factor_limit: int | None,
    use_batched_execution: bool = True,
) -> dict[str, pd.DataFrame]:
    inputs, prepared = prepare_country(country, factor_limit)
    result = run_country_online(
        country, inputs, prepared, operations, output, space, config,
        use_batched_execution=use_batched_execution)
    result["daily"] = independent_replay(
        {country: (inputs, prepared)}, result["decisions"])
    return result


def verify_daily_equivalence(
    online: pd.DataFrame,
    replayed: pd.DataFrame,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    keys = ["country", "market", "date"]
    left = online.sort_values(keys).reset_index(drop=True)
    right = replayed[
        replayed.policy == "residual_typed_gp"
    ].sort_values(keys).reset_index(drop=True)
    if not left[keys].equals(right[keys]):
        raise AssertionError("online and whole-period replay keys differ")
    errors = {
        column: float(np.max(np.abs(
            left[column].to_numpy(float) - right[column].to_numpy(float))))
        for column in ACCOUNT_COLUMNS
    }
    if max(errors.values(), default=0.0) > tolerance:
        raise AssertionError(
            f"online and whole-period residual replay differ: {errors}")
    return {
        "rows": len(left),
        "tolerance": tolerance,
        "max_absolute_error": max(errors.values(), default=0.0),
        "column_errors": errors,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-quarters", type=int)
    parser.add_argument("--factor-limit", type=int)
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--max-unique-evaluations", type=int, default=12)
    parser.add_argument("--complexity-penalty-per-extra-node", type=float,
                        default=0.0001)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--country-workers", type=int, choices=(1, 2),
                        default=2)
    parser.add_argument("--reference-scalar-execution", action="store_true",
                        help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.output = args.output or SMOKE_OUTPUT
        args.max_quarters = args.max_quarters or 4
        args.factor_limit = args.factor_limit or 1
        args.population = min(args.population, 6)
        args.generations = min(args.generations, 2)
        args.max_unique_evaluations = min(args.max_unique_evaluations, 8)
    else:
        args.output = args.output or DEFAULT_OUTPUT
    args.output.mkdir(parents=True, exist_ok=True)

    baseline = protected_operations()
    if args.max_quarters is not None:
        baseline = baseline.groupby(
            "country", as_index=False, group_keys=False
        ).head(args.max_quarters)
    space = ResidualTypedSpace()
    config = ResidualTypedGPConfig(
        population_size=args.population,
        generations=args.generations,
        complexity_penalty_per_extra_node=(
            args.complexity_penalty_per_extra_node),
        min_raw_predicted_gain=MIN_RAW_PREDICTED_GAIN,
        min_win_rate=MIN_WIN_RATE,
        max_unique_evaluations=args.max_unique_evaluations,
        seed=args.seed,
    )
    countries = ("china", "us")
    jobs = [(
        country,
        baseline[baseline.country == country].copy(),
        args.output,
        space,
        config,
        args.factor_limit,
        not args.reference_scalar_execution,
    ) for country in countries]
    if args.country_workers == 1:
        results = [run_country_job(*job) for job in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.country_workers
        ) as executor:
            futures = [executor.submit(run_country_job, *job) for job in jobs]
            results = [future.result() for future in futures]

    def combine(name: str) -> pd.DataFrame:
        frames = [result[name] for result in results if not result[name].empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    operations = combine("operations")
    decisions = combine("decisions")
    logs = combine("logs")
    online_daily = combine("online_daily")
    paired_cache = combine("paired_cache")
    paired_spot_audit = combine("paired_spot_audit")
    snapshots = combine("snapshots")
    programs = combine("programs")
    if not programs.empty:
        programs = programs.drop_duplicates("relative_program_id")
    daily = combine("daily")

    equivalence = verify_daily_equivalence(online_daily, daily)
    full_protocol = args.factor_limit is None and args.max_quarters is None
    protected_audit = verify_protected_reference(daily, full_protocol)
    performance, quarterly = summarize(daily)
    performance, quarterly = add_market_state_comparisons(
        performance, quarterly)

    for name, frame in {
        "operations.csv": operations,
        "decisions.csv": decisions,
        "gp_search_log.csv": logs,
        "online_residual_daily.csv": online_daily,
        "relative_paired_delta_cache.csv": paired_cache,
        "paired_cache_spot_audit.csv": paired_spot_audit,
        "snapshot_manifest.csv": snapshots,
        "program_catalog.csv": programs,
        "daily.csv": daily,
        "performance.csv": performance,
        "quarterly.csv": quarterly,
    }.items():
        write_frame(frame, args.output / name)

    protocol = {
        "status": "smoke" if args.smoke else "formal_development_replay",
        "countries": ["china", "us"],
        "policies": list(POLICIES),
        "protected_baseline": str(BASELINE_ROOT),
        "protected_operation_sha256": file_sha256(
            BASELINE_ROOT / "operation_quarterly.csv"),
        "protected_operation_selector": {
            "candidates": [
                "liquidity_high_soft", "liquidity_low_soft",
                "volatility_high_soft", "volatility_low_soft",
            ],
            "china": "best_positive_mean_gain_over_latest_2_completed_quarters",
            "us": (
                "best_positive_mean_gain_over_past_quarters_with_same_"
                "previous_quarter_market_return_sign"),
            "us_min_direction_matches_before_fallback_to_all_history": 3,
            "regression_model": None,
            "fallback": "original_A_when_no_candidate_mean_is_positive",
        },
        "immutable_base_formula": "A*(1+0.5*C0)",
        "residual_formula": "immutable_base*(1+c*G)",
        "residual_space": {
            "intensities": [0.0625, 0.125, 0.25],
            "identity": "c=0",
            "allowed_G": ["C0", "AND(C0,H)"],
            "free_single_allowed": False,
            "or_allowed": False,
        },
        "program_semantics_on_history": (
            "relative_program_rebound_to_each_historical_protected_C0"),
        "formula_rebuilt_from_original_A_each_quarter": True,
        "actual_holdings_and_cash_continuous_across_quarters": True,
        "candidate_and_baseline_share_saved_pretrade_snapshot": True,
        "training_labels": "settled_by_historical_quarter_end_only",
        "current_quarter_label_used_for_selection": False,
        "fitness": "recent3_mean_minus_0.5_standard_error",
        "deployment_gates": {
            "positive_quarters": "at_least_2_of_3",
            "lower_bound": "mean_minus_0.5_SE_strictly_positive",
            "raw_predicted_gain": "at_least_0.001_return_10bp",
            "fallback": "exact_identity_residual_c0",
            "parameters_frozen_not_swept": True,
        },
        "complexity": {
            "nodes_and_depth": "actual_bound_compiled_expression",
            "penalty_per_extra_node": (
                args.complexity_penalty_per_extra_node),
            "max_nodes": space.max_nodes,
            "max_depth": space.max_depth,
            "max_residual_atoms": space.max_residual_atoms,
        },
        "gp": asdict(config),
        "non_enumerative": (
            config.max_unique_evaluations
            < min(space.reachable_program_count(atom) for atom in (
                GateAtom("liquidity", "higher", 0),
                GateAtom("liquidity", "lower", 0),
                GateAtom("volatility", "higher", 0),
                GateAtom("volatility", "lower", 0),
            ))),
        "country_workers": args.country_workers,
        "batched_factor_execution": not args.reference_scalar_execution,
        "paired_cache_scalar_spot_audit": (
            paired_spot_audit.to_dict(orient="records")),
        "factor_limit": args.factor_limit,
        "max_quarters_per_country": args.max_quarters,
        "whole_period_replay_equivalence": equivalence,
        "protected_reference_audit": protected_audit,
    }
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2))
    (args.output / "equivalence_audit.json").write_text(json.dumps({
        "online_residual_vs_independent_whole_period": equivalence,
        "original_and_market_state_vs_frozen_reference": protected_audit,
        "batched_paired_cache_vs_scalar_reference": (
            paired_spot_audit.to_dict(orient="records")),
    }, ensure_ascii=False, indent=2))

    print(performance[[
        "country", "policy", "net_total_return",
        "net_total_return_vs_market_state", "annual_return_vs_market_state",
        "sharpe_vs_market_state", "information_ratio_vs_market_state",
    ]].to_string(index=False))
    print(f"outputs: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
