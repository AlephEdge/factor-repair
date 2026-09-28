from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .expressions import ARITY, Budget


@dataclass
class Config:
    """Frozen data, expression, and execution settings shared by GP methods."""

    factors: dict[str, str]
    features: dict[str, str]
    horizon: int = 1
    periods_per_year: int = 252
    cost_bps: float = 5.0
    fractions: list[float] = field(default_factory=lambda: [0.35, 0.30, 0.15, 0.20])
    constants: list[float] = field(default_factory=lambda: [0, 0.5, 1, 2])
    total_budget: Budget = field(default_factory=Budget)
    population_size: int = 20
    factor_formulas: dict[str, str] = field(default_factory=dict)
    max_factor_usage_fraction: float = 0.5
    max_support_factors_per_repair: int = 1
    max_repair_steps: int = 1
    min_improvement: float = 0.002
    min_ic_improvement: float = 0.002
    min_net_total_return: float = 0.0
    min_net_gain: float = 0.0
    min_profit_contribution: float = 0.0
    min_sharpe_gain: float = 0.0
    primary_metric: str = "rank_ic"
    risk_free_annual_rate: float = 0.0
    calibrate_direction: bool = False
    condition_min_dates: int = 5
    seed: int = 7
    dynamic_conditions: bool = False
    condition_thresholds: dict[str, list[float]] = field(default_factory=dict)
    execution: str = "long_short_demo"
    terminal_normalization: str = "raw"
    topk: int = 50
    n_drop: int = 5
    buy_cost_bps: float = 5.0
    sell_cost_bps: float = 15.0
    investment_fraction: float = 1.0
    confirmation_mode: str = "joint_search"
    repair_scope: str = "failed_only"
    repair_success: str = "strict_recovery"
    internal_repair_operators: list[str] = field(default_factory=list)

    def __post_init__(self):
        if (type(self.investment_fraction) not in (int, float)
                or not math.isfinite(self.investment_fraction)
                or not 0 <= self.investment_fraction <= 1):
            raise ValueError('investment_fraction must be in [0, 1]')
        if type(self.calibrate_direction) is not bool:
            raise ValueError('calibrate_direction must be boolean')
        if type(self.condition_min_dates) is not int or self.condition_min_dates < 5:
            raise ValueError('condition_min_dates must be at least five')
        if (type(self.risk_free_annual_rate) not in (int, float)
                or not math.isfinite(self.risk_free_annual_rate)
                or self.risk_free_annual_rate < 0):
            raise ValueError('risk_free_annual_rate must be finite and nonnegative')
        if type(self.dynamic_conditions) is not bool:
            raise ValueError('dynamic_conditions must be boolean')
        if self.dynamic_conditions:
            self.features = dict(self.features)
            self.condition_thresholds = dict(self.condition_thresholds)
            self.features['market_breadth'] = '20-day settled-return market breadth, centered at zero'
            self.condition_thresholds['market_breadth'] = [0]
            for factor in self.factors:
                name = f'recent_ic_{factor}'
                self.features[name] = f'{factor}: 60 settled-day mean Rank IC, refreshed every 20 sessions'
                self.condition_thresholds[name] = [0]
        if isinstance(self.total_budget, dict):
            self.total_budget = Budget(**self.total_budget)
        if not self.factors or set(self.factors) & set(self.features):
            raise ValueError("Factors must be nonempty and distinct from features")
        for name, meaning in {**self.factors, **self.features}.items():
            if (not name.isidentifier() or name.startswith("_") or name in ARITY
                    or name in {"date", "asset", "target"}):
                raise ValueError(f"Invalid factor/feature name: {name}")
            if not isinstance(meaning, str) or not meaning.strip():
                raise ValueError(f"Missing meaning: {name}")
        if self.factor_formulas and set(self.factor_formulas) != set(self.factors):
            raise ValueError("Factor formula registry must match the complete factor set")
        if (len(self.fractions) != 4 or any(x <= 0 for x in self.fractions)
                or abs(sum(self.fractions) - 1) > 1e-8):
            raise ValueError("Four positive split fractions must sum to one")
        for name in ["horizon", "periods_per_year", "population_size"]:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.population_size < 2:
            raise ValueError("population_size must contain at least two base factors")
        if self.horizon != 1:
            raise ValueError("Current backtest requires horizon=1")
        if self.execution not in {"long_short_demo", "long_only"}:
            raise ValueError("Unknown execution profile")
        if self.terminal_normalization not in {"raw", "cross_sectional_rank"}:
            raise ValueError(
                "terminal_normalization must be raw or cross_sectional_rank")
        if self.confirmation_mode not in {"joint_search", "holdout_gate", "direct_search"}:
            raise ValueError("confirmation_mode must be joint_search, holdout_gate or direct_search")
        if self.repair_scope not in {"failed_only", "all"}:
            raise ValueError("repair_scope must be failed_only or all")
        if self.repair_success not in {"strict_recovery", "relative_return"}:
            raise ValueError(
                "repair_success must be strict_recovery or relative_return")
        allowed_internal = {"lag1", "mean3", "window3", "window10"}
        if (len(self.internal_repair_operators)
                != len(set(self.internal_repair_operators))
                or not set(self.internal_repair_operators) <= allowed_internal):
            raise ValueError(
                "internal_repair_operators must be unique members of "
                "lag1, mean3, window3, window10")
        if (type(self.topk) is not int or type(self.n_drop) is not int
                or self.topk < 1 or not 0 <= self.n_drop <= self.topk):
            raise ValueError("Invalid topk/n_drop")
        numeric = [self.cost_bps, self.buy_cost_bps, self.sell_cost_bps,
                   self.min_improvement, self.min_ic_improvement,
                   self.min_net_total_return, self.min_net_gain,
                   self.min_profit_contribution, self.min_sharpe_gain]
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
               for x in numeric):
            raise ValueError("Costs and tolerances must be finite and nonnegative")
        if self.primary_metric not in {
                "rank_ic", "net_mean", "net_total_return",
                "net_excess_total_return", "sharpe"}:
            raise ValueError(
                "primary_metric must be rank_ic, net_mean, net_total_return, "
                "net_excess_total_return, or sharpe")
        if (type(self.max_factor_usage_fraction) not in (int, float)
                or not math.isfinite(self.max_factor_usage_fraction)
                or not 0 < self.max_factor_usage_fraction <= 1):
            raise ValueError("max_factor_usage_fraction must be in (0, 1]")
        if (type(self.max_support_factors_per_repair) is not int
                or self.max_support_factors_per_repair < 0):
            raise ValueError("max_support_factors_per_repair must be nonnegative")
        if type(self.max_repair_steps) is not int or not 1 <= self.max_repair_steps <= 2:
            raise ValueError("max_repair_steps must be one or two")
        budget = self.total_budget
        if (any(type(x) is not int for x in [budget.nodes, budget.depth, budget.constants])
                or budget.nodes < 1 or budget.depth < 1 or budget.constants < 0):
            raise ValueError("Invalid AST budget")
        if budget.nodes > 63 or budget.depth > 12:
            raise ValueError("AST budget exceeds symbolic computation limits")
        if (not self.constants
                or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                       for x in self.constants)):
            raise ValueError("Constants must be finite and nonnegative")
        for name, values in self.condition_thresholds.items():
            if name not in self.features or not values or any(v not in self.constants for v in values):
                raise ValueError('Condition thresholds must use available features and frozen constants')

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls(**json.loads(Path(path).read_text()))

    def as_dict(self):
        return asdict(self)

    @property
    def return_metric(self) -> str:
        return ("net_excess_total_return"
                if self.primary_metric == "net_excess_total_return"
                else "net_total_return")

    @property
    def risk_adjusted_metric(self) -> str:
        return ("information_ratio"
                if self.primary_metric == "net_excess_total_return"
                else "sharpe")

    @property
    def internal_terminal_names(self) -> set[str]:
        return {
            f"IR_{operator.upper()}_{factor}"
            for operator in self.internal_repair_operators
            for factor in self.factors
            if not operator.startswith("window") or factor.endswith("5")
        }

    @property
    def internal_variant_sources(self) -> dict[str, str]:
        result = {}
        for operator in self.internal_repair_operators:
            if not operator.startswith("window"):
                continue
            window = operator.removeprefix("window")
            for factor in self.factors:
                if factor.endswith("5"):
                    result[f"IR_{operator.upper()}_{factor}"] = factor[:-1] + window
        return result
