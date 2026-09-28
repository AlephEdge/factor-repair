#!/usr/bin/env python3
"""Causal two-country replay of the protected strongly typed repair GP.

The corrected ``market_state`` policy is an immutable comparison arm and the
protected incumbent for every quarter.  Typed GP may extend that quarter's
single gate with one additional AND/OR condition, but every deployed formula
is rebuilt from the original factor ``A``.  Formula history never accumulates;
only the actually traded portfolio state carries across quarter boundaries.

Candidate fitness is computed on demand from the latest three completed
quarters.  Every candidate and the protected baseline branch from the exact
same saved pre-trade state.  Only rows whose labels settled by the historical
quarter end are used.  The current quarter is deployed only after selection
and can never contribute its own label.

Historical semantics are deliberately absolute: the same canonical candidate
program is replayed in every historical quarter and compared with that
quarter's protected market-state formula.  The incumbent atom is not rebound
to the historical incumbent.  This answers whether today's proposed formula
would have beaten the protected policy on the recent realized prefixes.
"""
from __future__ import annotations

import argparse
import copy
import concurrent.futures
import gzip
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from factor_repair.data import Panel  # noqa: E402
from factor_repair.evaluation import Evaluator  # noqa: E402
from factor_repair.execution import (  # noqa: E402
    average_long_only_portfolios,
    long_only_portfolio,
)
from factor_repair.expressions import evaluate  # noqa: E402
from factor_repair.research_data import load_research_panel  # noqa: E402
from gp_repair.market_operator_gp import OperatorFitness, SoftConditionGenome  # noqa: E402
from gp_repair.typed_repair_gp import (  # noqa: E402
    BinaryGate,
    GateAtom,
    ProtectedTypedRepairGP,
    SoftRepairProgram,
    TypedRepairGPConfig,
    TypedRepairSearchResult,
    TypedRepairSpace,
)
from scripts.analysis.evaluate_market_specific_operations import (  # noqa: E402
    country_inputs,
    summarize,
)
from scripts.analysis.evaluate_online_policy_portfolio import (  # noqa: E402
    average_accounts,
    continuous_accounts,
    daily_rows,
    directions as china_directions,
)
from scripts.analysis.evaluate_us_external import frozen_directions  # noqa: E402


BASELINE_ROOT = ROOT / "runs" / "market_specific_operations"
DEFAULT_OUTPUT = ROOT / "runs" / "typed_repair_gp"
SMOKE_OUTPUT = ROOT / "runs" / "typed_repair_gp_smoke"
POLICIES = ("original", "market_state", "typed_gp")
FIXED_OPERATIONS = {
    "liquidity_high_soft": ("liquidity", "higher"),
    "liquidity_low_soft": ("liquidity", "lower"),
    "volatility_high_soft": ("volatility", "higher"),
    "volatility_low_soft": ("volatility", "lower"),
}
ACCOUNT_COLUMNS = (
    "net_return", "benchmark_return", "excess_return", "turnover", "cost",
    "cash_weight", "stale_weight",
)


def compound(values: pd.Series | np.ndarray) -> float:
    return float(np.prod(1 + np.asarray(values, float)) - 1)


def country_equal_weight_return(market_daily_returns: list[pd.Series]) -> float:
    """Daily equal-weight the overlapping universes, then compound once."""
    if not market_daily_returns:
        raise ValueError("country return requires at least one market account")
    aligned = pd.concat(market_daily_returns, axis=1)
    if aligned.isna().any().any():
        raise ValueError("market accounts do not share an identical calendar")
    return compound(aligned.mean(axis=1))


def quarter_index(value: str) -> int:
    period = pd.Period(value, freq="Q")
    return period.year * 4 + period.quarter


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protected_operations() -> pd.DataFrame:
    values = pd.read_csv(BASELINE_ROOT / "operation_quarterly.csv")
    values = values[values.policy == "market_state"].copy()
    if values.duplicated(["country", "quarter"]).any():
        raise ValueError("protected market-state operations are not unique")
    values["quarter_index"] = values.quarter.map(quarter_index)
    for country, rows in values.groupby("country"):
        indices = sorted(rows.quarter_index)
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(f"protected quarters are not contiguous for {country}")
    return values.sort_values(["country", "quarter"]).reset_index(drop=True)


def legacy_operator(candidate: str) -> SoftConditionGenome:
    if candidate == "original":
        return SoftConditionGenome.identity(source="protected_market_state")
    if candidate not in FIXED_OPERATIONS:
        raise ValueError(f"unknown protected operation: {candidate}")
    feature, direction = FIXED_OPERATIONS[candidate]
    return SoftConditionGenome(
        feature, direction, 0, 0.5, source="protected_market_state")


def protected_program(candidate: str) -> SoftRepairProgram | None:
    operator = legacy_operator(candidate)
    if operator.is_identity:
        return None
    return SoftRepairProgram(
        GateAtom(operator.feature, operator.direction, 0), 0.5,
        source="protected_seed",
        lineage=(f"protected_market_state:{candidate}",),
    )


def expression(program: SoftRepairProgram | None, factor: str) -> str:
    result = factor if program is None else program.compile(factor)
    if result.count(factor) != 1:
        raise AssertionError("repair expression does not contain A exactly once")
    return result


def program_key(program: SoftRepairProgram | None) -> str:
    return "identity" if program is None else stable_json(program.canonical_key)


def program_id(program: SoftRepairProgram | None) -> str:
    return "original" if program is None else "typed_" + digest_text(
        program_key(program))[:12]


def subset_inputs(country: str, factor_limit: int | None) -> dict:
    inputs = dict(country_inputs(country))
    cfg = copy.deepcopy(inputs["config"])
    if factor_limit is not None:
        if factor_limit < 1:
            raise ValueError("factor_limit must be positive")
        names = list(cfg.factors)[:factor_limit]
        cfg.factors = {name: cfg.factors[name] for name in names}
        if cfg.factor_formulas:
            cfg.factor_formulas = {
                name: cfg.factor_formulas[name] for name in names
            }
        # Dynamic-condition configs materialize one ``recent_ic_*`` feature
        # per original factor during Config construction.  A smoke subset must
        # remove the orphaned feature declarations as well as the factors;
        # otherwise Panel correctly asks the smaller dataset for columns that
        # can no longer be produced.
        retained_states = {f"recent_ic_{name}" for name in names}
        cfg.features = {
            name: meaning for name, meaning in cfg.features.items()
            if not name.startswith("recent_ic_") or name in retained_states
        }
        cfg.condition_thresholds = {
            name: values for name, values in cfg.condition_thresholds.items()
            if name in cfg.features
        }
    inputs["config"] = cfg
    return inputs


@dataclass
class QuarterView:
    full_mask: np.ndarray
    settled_mask: np.ndarray
    full_frame: pd.DataFrame
    settled_frame: pd.DataFrame
    quarter_end: pd.Timestamp
    max_settled_label_end: pd.Timestamp


def make_quarter_view(
    frame: pd.DataFrame,
    quarter: str,
    row_quarters: np.ndarray | None = None,
) -> QuarterView:
    period = pd.Period(quarter, freq="Q")
    quarter_end = period.end_time.normalize()
    if row_quarters is None:
        row_quarters = frame.date.dt.to_period("Q").astype(str).to_numpy()
    elif len(row_quarters) != len(frame):
        raise ValueError("precomputed quarter labels do not match the frame")
    full_mask = row_quarters == quarter
    full_frame = frame.loc[full_mask].reset_index(drop=True)
    if full_frame.empty:
        raise ValueError(f"quarter {quarter} is absent from execution frame")
    settlement = full_frame.groupby("date").label_end.max().sort_index()
    settled_by_date = settlement <= quarter_end
    # Settled training rows must be a prefix.  A False->True transition would
    # allow a future label while skipping an earlier unresolved one.
    if settled_by_date.cummin().ne(settled_by_date).any():
        raise AssertionError(f"settled labels are not a prefix in {quarter}")
    settled_dates = set(settlement.index[settled_by_date])
    settled_mask = full_mask & frame.date.isin(settled_dates).to_numpy(bool)
    settled_frame = frame.loc[settled_mask].reset_index(drop=True)
    if settled_frame.date.nunique() < 10:
        raise ValueError(f"quarter {quarter} has too few settled trading days")
    max_label = pd.Timestamp(settled_frame.label_end.max())
    if max_label > quarter_end:
        raise AssertionError("training label crosses the historical quarter end")
    if not full_frame.date.is_monotonic_increasing:
        raise AssertionError("quarter execution frame is not date sorted")
    return QuarterView(
        full_mask, settled_mask, full_frame, settled_frame,
        quarter_end, max_label,
    )


def prepare_country(country: str, factor_limit: int | None) -> tuple[dict, dict]:
    inputs = subset_inputs(country, factor_limit)
    cfg = inputs["config"]
    prepared = {}
    for market in inputs["markets"]:
        if country == "china":
            raw, provenance = load_research_panel(
                inputs["data_root"], market, "2016-01-01", "2025-12-31")
            complete = Panel.from_frame(raw, cfg, provenance).frame
            directions = china_directions(complete, cfg, provenance)
        else:
            raw, provenance = load_research_panel(
                inputs["data_root"], market, *inputs["evaluation_dates"])
            complete = Panel.from_frame(raw, cfg, provenance).frame
            directions = frozen_directions(
                cfg, inputs["data_root"], market,
                "2008-01-01", "2011-12-31")
        start, end = inputs["evaluation_dates"]
        frame = complete[
            complete.date.between(start, end)
            & (complete.label_end <= pd.Timestamp(end))
        ].reset_index(drop=True)
        evaluator = Evaluator(
            Panel(complete, {"continuous": frame}, {}, provenance), cfg)
        evaluator.set_factor_directions(directions)
        prepared[market] = {
            "frame": frame,
            "environment": evaluator.env("continuous"),
            "directions": directions,
            "views": {},
            "row_quarters": frame.date.dt.to_period("Q").astype(str).to_numpy(),
        }
    return inputs, prepared


def view_for(market_data: dict, quarter: str) -> QuarterView:
    if quarter not in market_data["views"]:
        market_data["views"][quarter] = make_quarter_view(
            market_data["frame"], quarter, market_data["row_quarters"])
    return market_data["views"][quarter]


def clone_state(state: dict | None) -> dict | None:
    return None if state is None else {
        "cash": float(state["cash"]),
        "positions": {
            str(asset): float(value)
            for asset, value in state["positions"].items()
        },
    }


def save_common_prefix_snapshot(
    output: Path,
    country: str,
    quarter: str,
    states: dict[tuple[str, str], dict | None],
) -> dict[str, Any]:
    payload = {
        "country": country,
        "quarter": quarter,
        "timing": "immediately_before_first_quarter_rebalance",
        "states": {
            market: {
                factor: clone_state(state)
                for (item_market, factor), state in sorted(states.items())
                if item_market == market
            }
            for market in sorted({key[0] for key in states})
        },
    }
    path = output / "common_prefix_snapshots" / country / f"{quarter}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    # A fixed gzip mtime makes the manifest hash a function of the state only,
    # rather than the wall-clock second in which the replay was launched.
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    path.write_bytes(gzip.compress(serialized, mtime=0))
    return {
        "country": country,
        "quarter": quarter,
        "path": str(path),
        "sha256": file_sha256(path),
        "market_count": len(payload["states"]),
        "factor_state_count": sum(len(value) for value in payload["states"].values()),
        "nonempty_position_states": sum(
            state is not None and bool(state["positions"])
            for market in payload["states"].values()
            for state in market.values()
        ),
    }


class PairedReplayCache:
    """On-demand counterfactual labels from saved actual-policy prefixes."""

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
        self.programs: dict[tuple[str, str], SoftRepairProgram] = {}
        self.baseline_returns: dict[str, float] = {}

    def _aggregate_return(
        self, quarter: str, program: SoftRepairProgram | None,
    ) -> float:
        if not self.use_batched_execution:
            return self._aggregate_return_reference(quarter, program)
        market_daily_returns = []
        cfg = self.inputs["config"]
        for market in self.inputs["markets"]:
            data = self.prepared[market]
            view = view_for(data, quarter)
            settled_environment = {
                name: values[view.settled_mask]
                for name, values in data["environment"].items()
            }
            signals, states = [], []
            for factor in cfg.factors:
                formula = expression(program, factor)
                signals.append(evaluate(formula, settled_environment))
                states.append(clone_state(
                    self.snapshots[(quarter, market, factor)]))
            account = average_long_only_portfolios(
                view.settled_frame, np.asarray(signals), cfg,
                initial_states=states)
            market_daily_returns.append(account.net_return)
        # Match the final country metric exactly: equal-weight the two
        # overlapping universes every day, then compound the one daily series.
        return country_equal_weight_return(market_daily_returns)

    def _aggregate_return_reference(
        self, quarter: str, program: SoftRepairProgram | None,
    ) -> float:
        """Original one-DataFrame-per-factor path, retained for audits."""
        market_daily_returns = []
        cfg = self.inputs["config"]
        for market in self.inputs["markets"]:
            data = self.prepared[market]
            view = view_for(data, quarter)
            settled_environment = {
                name: values[view.settled_mask]
                for name, values in data["environment"].items()
            }
            accounts = []
            for factor in cfg.factors:
                formula = expression(program, factor)
                signal = evaluate(formula, settled_environment)
                state = clone_state(self.snapshots[(quarter, market, factor)])
                accounts.append(long_only_portfolio(
                    view.settled_frame, signal, cfg, initial_state=state))
            market_daily_returns.append(average_accounts(accounts).net_return)
        return country_equal_weight_return(market_daily_returns)

    def baseline_return(self, quarter: str) -> float:
        if quarter not in self.baseline_returns:
            candidate = str(self.operations.loc[quarter, "candidate"])
            self.baseline_returns[quarter] = self._aggregate_return(
                quarter, protected_program(candidate))
        return self.baseline_returns[quarter]

    def paired_delta(
        self,
        program: SoftRepairProgram,
        historical_quarter: str,
        requested_for: str,
    ) -> dict[str, Any]:
        if quarter_index(historical_quarter) >= quarter_index(requested_for):
            raise AssertionError("current/future quarter requested as training label")
        key = (historical_quarter, program_key(program))
        if key not in self.records:
            self.programs[key] = program
            protected_return = self.baseline_return(historical_quarter)
            candidate_return = self._aggregate_return(
                historical_quarter, program)
            view_labels = [
                view_for(self.prepared[market], historical_quarter)
                .max_settled_label_end
                for market in self.inputs["markets"]
            ]
            self.records[key] = {
                "country": self.country,
                "historical_quarter": historical_quarter,
                "program_id": program_id(program),
                "program_key": program_key(program),
                "expression_template": program.compile("A"),
                "condition_atoms": program.atom_count,
                "complexity_nodes": program.node_count,
                "complexity_depth": program.depth,
                "candidate_return": candidate_return,
                "protected_return": protected_return,
                "paired_delta": candidate_return - protected_return,
                "max_training_label_end": str(max(view_labels).date()),
                "quarter_end": str(
                    pd.Period(historical_quarter, freq="Q")
                    .end_time.normalize().date()),
                "snapshot_sha256": self.snapshot_hashes[historical_quarter],
                "program_semantics": "absolute_canonical_no_incumbent_rebinding",
                "first_requested_for": requested_for,
                "last_requested_for": requested_for,
                "request_count": 1,
            }
        else:
            record = self.records[key]
            record["last_requested_for"] = requested_for
            record["request_count"] += 1
        return self.records[key]

    def spot_audit(self, tolerance: float = 1e-12) -> dict[str, Any]:
        """Recompute one cached paired label through the scalar reference."""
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
        protected = protected_program(
            str(self.operations.loc[quarter, "candidate"]))
        protected_return = self._aggregate_return_reference(quarter, protected)
        paired_delta = candidate_return - protected_return
        errors = {
            "candidate_return": abs(candidate_return - record["candidate_return"]),
            "protected_return": abs(protected_return - record["protected_return"]),
            "paired_delta": abs(paired_delta - record["paired_delta"]),
        }
        if max(errors.values()) > tolerance:
            raise AssertionError(
                f"batched paired-cache audit failed for {self.country}: {errors}")
        return {
            "country": self.country,
            "status": "passed",
            "historical_quarter": quarter,
            "program_id": record["program_id"],
            "tolerance": tolerance,
            **{f"absolute_error_{name}": value
               for name, value in errors.items()},
        }

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.records.values()).sort_values(
            ["historical_quarter", "program_id"]
        ) if self.records else pd.DataFrame()


def recent_fitness_evaluator(
    cache: PairedReplayCache,
    current_quarter: str,
    completed_quarters: list[str],
    recent_quarters: int,
    se_penalty: float,
    protected_incumbent: SoftRepairProgram,
):
    history = completed_quarters[-recent_quarters:]
    if len(history) != recent_quarters:
        raise ValueError("recent fitness requires a complete history window")
    if any(quarter_index(item) >= quarter_index(current_quarter)
           for item in history):
        raise AssertionError("fitness window includes current/future quarter")

    def evaluator(program: SoftRepairProgram) -> OperatorFitness:
        if program.canonical_key == protected_incumbent.canonical_key:
            # The current protected formula defines zero incremental value.
            # Replaying that absolute formula in quarters with different
            # historical baselines would give a nonzero number and break the
            # safety-overlay interpretation.
            return OperatorFitness(0.0, metrics={
                "protected_control": True,
                "recent_quarters": list(history),
                "recent_mean_paired_delta": 0.0,
                "recent_standard_error": 0.0,
                "se_penalty": se_penalty,
                "max_training_quarter_index": max(map(quarter_index, history)),
                "decision_quarter_index": quarter_index(current_quarter),
            })
        records = [
            cache.paired_delta(program, quarter, current_quarter)
            for quarter in history
        ]
        deltas = np.asarray([row["paired_delta"] for row in records], float)
        standard_error = (
            float(deltas.std(ddof=1) / math.sqrt(len(deltas)))
            if len(deltas) > 1 else 0.0
        )
        mean = float(deltas.mean())
        return OperatorFitness(
            objective=mean - se_penalty * standard_error,
            metrics={
                "recent_quarters": list(history),
                "recent_mean_paired_delta": mean,
                "recent_standard_error": standard_error,
                "se_penalty": se_penalty,
                "worst_paired_delta": float(deltas.min()),
                "win_rate": float((deltas > 0).mean()),
                "max_training_quarter_index": max(map(quarter_index, history)),
                "decision_quarter_index": quarter_index(current_quarter),
            },
        )

    return evaluator, history


def fallback_result(
    incumbent: SoftRepairProgram | None,
    reason: str,
    space: TypedRepairSpace,
) -> TypedRepairSearchResult:
    reachable = (
        0 if incumbent is None
        else space.reachable_program_count(incumbent.condition)
    )
    return TypedRepairSearchResult(
        incumbent, incumbent, None, None, False, reason,
        reachable, 0, (), ())


def run_country_online(
    country: str,
    inputs: dict,
    prepared: dict,
    operations: pd.DataFrame,
    output: Path,
    space: TypedRepairSpace,
    config: TypedRepairGPConfig,
    recent_quarters: int,
    se_penalty: float,
    use_batched_execution: bool = True,
) -> dict[str, pd.DataFrame]:
    cfg = inputs["config"]
    actual_states: dict[tuple[str, str], dict | None] = {
        (market, factor): None
        for market in inputs["markets"]
        for factor in cfg.factors
    }
    snapshots: dict[tuple[str, str, str], dict | None] = {}
    snapshot_hashes: dict[str, str] = {}
    snapshot_rows, operation_rows, decision_rows = [], [], []
    log_rows, daily_parts, program_rows = [], [], []
    completed_quarters: list[str] = []
    cache = PairedReplayCache(
        country, inputs, prepared, operations, snapshots, snapshot_hashes,
        use_batched_execution=use_batched_execution)

    for operation in operations.itertuples(index=False):
        quarter = str(operation.quarter)
        for (market, factor), state in actual_states.items():
            snapshots[(quarter, market, factor)] = clone_state(state)
        snapshot_record = save_common_prefix_snapshot(
            output, country, quarter, actual_states)
        snapshot_rows.append(snapshot_record)
        snapshot_hashes[quarter] = snapshot_record["sha256"]

        incumbent = protected_program(str(operation.candidate))
        if incumbent is None:
            result = fallback_result(
                None, "protected_policy_selected_original", space)
            history_used: list[str] = []
        elif len(completed_quarters) < recent_quarters:
            result = fallback_result(
                incumbent, "insufficient_completed_history", space)
            history_used = list(completed_quarters)
        else:
            evaluator, history_used = recent_fitness_evaluator(
                cache, quarter, completed_quarters,
                recent_quarters, se_penalty, incumbent)
            # A deterministic but different evolutionary stream per decision.
            decision_seed = (
                config.seed + quarter_index(quarter)
                + (0 if country == "china" else 1_000_003)
            )
            search = ProtectedTypedRepairGP(
                replace(config, seed=decision_seed), space)
            result = search.search(incumbent, evaluator)

        selected = result.selected
        if not result.improved and selected is not incumbent:
            raise AssertionError("failed GP decision did not return incumbent")
        operation_rows.append({
            "country": country,
            "quarter": quarter,
            "protected_candidate": operation.candidate,
            "protected_program_id": program_id(incumbent),
            "selected_program_id": program_id(selected),
            "selected_program_key": program_key(selected),
            "selected_expression_template": (
                "A" if selected is None else selected.compile("A")),
            "selected_atoms": 0 if selected is None else selected.atom_count,
            "selected_nodes": 1 if selected is None else selected.node_count,
            "selected_depth": 1 if selected is None else selected.depth,
            "selected_lineage": stable_json(
                [] if selected is None else list(selected.lineage)),
            "improved": result.improved,
            "fallback_reason": result.fallback_reason,
            "incumbent_raw_score": (
                np.nan if result.incumbent_score is None
                else result.incumbent_score.raw.objective),
            "incumbent_adjusted_score": (
                np.nan if result.incumbent_score is None
                else result.incumbent_score.adjusted_objective),
            "selected_raw_score": (
                np.nan if result.selected_score is None
                else result.selected_score.raw.objective),
            "selected_adjusted_score": (
                np.nan if result.selected_score is None
                else result.selected_score.adjusted_objective),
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
            log_rows.append({
                "country": country, "quarter": quarter,
                "record_type": "evaluation", "generation": item.generation,
                "payload": stable_json(item.as_dict()),
            })
            program_rows.append({
                "program_id": program_id(item.program),
                "program_key": program_key(item.program),
                "expression_template": item.program.compile("A"),
                "atoms": item.program.atom_count,
                "nodes": item.program.node_count,
                "depth": item.program.depth,
                "source": item.program.source,
                "lineage": stable_json(list(item.program.lineage)),
            })

        # Deploy only after the decision.  Formula starts from the original A;
        # the real holdings/cash state, and only that state, crosses quarters.
        for market in inputs["markets"]:
            data = prepared[market]
            view = view_for(data, quarter)
            full_environment = {
                name: values[view.full_mask]
                for name, values in data["environment"].items()
            }
            factors = list(cfg.factors)
            formulas = [expression(selected, factor) for factor in factors]
            signals = [
                evaluate(formula, full_environment) for formula in formulas
            ]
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
                    item.attrs["terminal_state"] for item in factor_accounts
                ]
            for factor_index, factor in enumerate(factors):
                formula = formulas[factor_index]
                actual_states[(market, factor)] = clone_state(
                    terminal_states[factor_index])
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
                        "country": country, "policy": "typed_gp",
                        "market": market, "quarter": quarter,
                        "factor": factor,
                        "candidate": program_id(selected),
                        "expression": formula,
                    },
                ))
            daily = pd.DataFrame(daily_rows(
                market, quarter, "typed_gp",
                account[list(ACCOUNT_COLUMNS)]))
            daily["country"] = country
            daily_parts.append(daily)

        completed_quarters.append(quarter)
        if completed_quarters[-1] != quarter:
            raise AssertionError("completed-quarter ledger is inconsistent")
        # Checkpoint expensive on-demand labels after every deployed quarter.
        cache.frame().to_csv(
            output / f"{country}_paired_delta_cache.csv",
            index=False, float_format="%.12g")
        print(
            f"typed GP {country}/{quarter}: {operation.candidate} -> "
            f"{program_id(selected)}; evaluated={result.attempted_unique_count}",
            flush=True,
        )

    operations_frame = pd.DataFrame(operation_rows)
    if not operations_frame.empty:
        leakage = operations_frame[
            operations_frame.max_training_quarter_index.fillna(-np.inf)
            >= operations_frame.decision_quarter_index
        ]
        if len(leakage):
            raise AssertionError("a decision used its current/future quarter")
    return {
        "operations": operations_frame,
        "decisions": pd.DataFrame(decision_rows),
        "logs": pd.DataFrame(log_rows),
        "online_daily": pd.concat(daily_parts, ignore_index=True),
        "paired_cache": cache.frame(),
        "paired_spot_audit": pd.DataFrame([cache.spot_audit()]),
        "snapshots": pd.DataFrame(snapshot_rows),
        "programs": pd.DataFrame(program_rows).drop_duplicates(
            "program_id") if program_rows else pd.DataFrame(),
    }


def independent_replay(
    countries: dict[str, tuple[dict, dict]],
    decisions: pd.DataFrame,
) -> pd.DataFrame:
    daily_parts = []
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
            daily_parts.append(daily)
    return pd.concat(daily_parts, ignore_index=True)


def run_country_job(
    country: str,
    operations: pd.DataFrame,
    output: Path,
    space: TypedRepairSpace,
    config: TypedRepairGPConfig,
    recent_quarters: int,
    se_penalty: float,
    factor_limit: int | None,
    use_batched_execution: bool = True,
) -> dict[str, pd.DataFrame]:
    """Prepare, search, and independently replay one isolated country."""
    inputs, prepared = prepare_country(country, factor_limit)
    result = run_country_online(
        country, inputs, prepared, operations, output,
        space, config, recent_quarters, se_penalty,
        use_batched_execution=use_batched_execution,
    )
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
    right = replayed[replayed.policy == "typed_gp"].sort_values(
        keys).reset_index(drop=True)
    if not left[keys].equals(right[keys]):
        raise AssertionError("online and whole-period replay date keys differ")
    errors = {
        column: float(np.max(np.abs(
            left[column].to_numpy(float) - right[column].to_numpy(float))))
        for column in ACCOUNT_COLUMNS
    }
    if max(errors.values(), default=0) > tolerance:
        raise AssertionError(
            f"online and whole-period typed GP replay differ: {errors}")
    return {
        "rows": len(left),
        "tolerance": tolerance,
        "max_absolute_error": max(errors.values(), default=0.0),
        "column_errors": errors,
    }


def add_market_state_comparisons(
    performance: pd.DataFrame,
    quarterly: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = (
        "net_total_return", "annual_return", "sharpe", "information_ratio",
        "max_drawdown", "mean_daily_turnover", "total_cost",
    )
    result = performance.copy()
    reference = result[result.policy == "market_state"].set_index("country")
    for metric in metrics:
        result[f"{metric}_vs_market_state"] = [
            row[metric] - reference.loc[row.country, metric]
            for _, row in result.iterrows()
        ]
    quarters = quarterly.copy()
    state = quarters[quarters.policy == "market_state"][
        ["country", "quarter", "return_"]
    ].rename(columns={"return_": "market_state_return"})
    quarters = quarters.merge(
        state, on=["country", "quarter"], validate="many_to_one")
    quarters["gain_vs_market_state"] = (
        quarters.return_ - quarters.market_state_return)
    return result, quarters


def verify_protected_reference(
    daily: pd.DataFrame,
    enabled: bool,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    if not enabled:
        return {"status": "skipped_subset_smoke"}
    reference = pd.read_csv(BASELINE_ROOT / "daily.csv")
    keys = ["country", "market", "policy", "date"]
    wanted = ("original", "market_state")
    left = daily[daily.policy.isin(wanted)].sort_values(keys).reset_index(drop=True)
    right = reference[reference.policy.isin(wanted)].sort_values(
        keys).reset_index(drop=True)
    if not left[keys].equals(right[keys]):
        raise AssertionError("protected replay keys differ from frozen result")
    errors = {
        column: float(np.max(np.abs(
            left[column].to_numpy(float) - right[column].to_numpy(float))))
        for column in ACCOUNT_COLUMNS
    }
    if max(errors.values(), default=0) > tolerance:
        raise AssertionError(f"protected market-state result changed: {errors}")
    return {"status": "passed", "column_errors": errors}


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.12g")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-quarters", type=int)
    parser.add_argument("--factor-limit", type=int)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--max-unique-evaluations", type=int, default=24)
    parser.add_argument("--recent-quarters", type=int, default=3)
    parser.add_argument("--se-penalty", type=float, default=0.25)
    parser.add_argument("--complexity-penalty-per-node", type=float,
                        default=0.0001)
    parser.add_argument("--min-improvement", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument(
        "--country-workers", type=int, choices=(1, 2), default=2,
        help="run the two data-independent countries concurrently",
    )
    parser.add_argument(
        "--reference-scalar-execution", action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.output = args.output or SMOKE_OUTPUT
        args.max_quarters = args.max_quarters or 4
        args.factor_limit = args.factor_limit or 2
        args.population = min(args.population, 10)
        args.generations = min(args.generations, 2)
        args.max_unique_evaluations = min(args.max_unique_evaluations, 12)
    else:
        args.output = args.output or DEFAULT_OUTPUT
    if args.recent_quarters < 1:
        raise ValueError("recent_quarters must be positive")
    if not math.isfinite(args.se_penalty) or args.se_penalty < 0:
        raise ValueError("se_penalty must be finite and nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)

    baseline = protected_operations()
    if args.max_quarters is not None:
        baseline = baseline.groupby("country", as_index=False, group_keys=False).head(
            args.max_quarters)
    space = TypedRepairSpace()
    config = TypedRepairGPConfig(
        population_size=args.population,
        generations=args.generations,
        complexity_penalty_per_node=args.complexity_penalty_per_node,
        min_improvement=args.min_improvement,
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
        args.recent_quarters,
        args.se_penalty,
        args.factor_limit,
        not args.reference_scalar_execution,
    ) for country in countries]
    if args.country_workers == 1:
        results = [run_country_job(*job) for job in jobs]
    else:
        # Countries share no observations, account states, random streams, or
        # output files.  Process isolation also avoids nested thread pools in
        # numerical libraries changing the deterministic GP order.
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.country_workers
        ) as executor:
            futures = [executor.submit(run_country_job, *job) for job in jobs]
            # Consume in fixed country order so combined CSV order is stable.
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
    programs = combine("programs").drop_duplicates(
        "program_id") if any(not result["programs"].empty for result in results) \
        else pd.DataFrame()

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
        "online_typed_daily.csv": online_daily,
        "paired_delta_cache.csv": paired_cache,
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
        "program_semantics_on_history": (
            "absolute_canonical_program_no_incumbent_rebinding"),
        "formula_rebuilt_from_original_A_each_quarter": True,
        "actual_meta_policy_holdings_continuous_across_quarters": True,
        "candidate_and_baseline_share_saved_pretrade_snapshot": True,
        "training_labels": "settled_by_historical_quarter_end_only",
        "current_quarter_label_used_for_selection": False,
        "fitness": (
            f"latest_{args.recent_quarters}_completed_quarter_mean_paired_delta"
            f"_minus_{args.se_penalty:g}_standard_error"),
        "protected_incumbent_objective": 0.0,
        "deployment_requires_positive_raw_and_adjusted_gain": True,
        "complexity": {
            "nodes_and_depth": "actual_compiled_expression",
            "penalty_per_extra_node": args.complexity_penalty_per_node,
            "max_nodes": space.max_nodes,
            "max_depth": space.max_depth,
            "max_atoms": space.max_atoms,
        },
        "gp": asdict(config),
        "country_workers": args.country_workers,
        "batched_factor_execution": not args.reference_scalar_execution,
        "paired_cache_scalar_spot_audit": paired_spot_audit.to_dict(
            orient="records"),
        "factor_limit": args.factor_limit,
        "max_quarters_per_country": args.max_quarters,
        "whole_period_replay_equivalence": equivalence,
        "protected_reference_audit": protected_audit,
    }
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2))
    (args.output / "equivalence_audit.json").write_text(json.dumps({
        "online_typed_vs_independent_whole_period": equivalence,
        "original_and_market_state_vs_frozen_reference": protected_audit,
        "batched_paired_cache_vs_scalar_reference": (
            paired_spot_audit.to_dict(orient="records")),
    }, ensure_ascii=False, indent=2))

    print(performance[[
        "country", "policy", "net_total_return", "net_total_return_delta",
        "net_total_return_vs_market_state", "annual_return_vs_market_state",
        "sharpe_vs_market_state", "information_ratio_vs_market_state",
    ]].to_string(index=False))
    print(f"outputs: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
