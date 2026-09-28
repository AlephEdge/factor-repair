"""Cross-sectional metrics, portfolio simulation, and condition diagnostics."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from .config import Config
from .data import Panel, environment
from .expressions import evaluate


def correlation(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def daily_ic(frame: pd.DataFrame, signal: np.ndarray, rank: bool = True) -> np.ndarray:
    dates = frame.date
    valid = frame.get("label_valid", pd.Series(True, index=frame.index)).astype(bool)
    x = pd.Series(np.asarray(signal), index=frame.index).where(valid)
    y = frame.target.where(valid)
    usable = x.groupby(dates).count().ge(5) & x.groupby(dates).std().gt(1e-12)
    if rank:
        x = x.groupby(dates).rank(method="average")
        y = y.groupby(dates).rank(method="average")
    centered_x = x - x.groupby(dates).transform("mean")
    centered_y = y - y.groupby(dates).transform("mean")
    numerator = (centered_x * centered_y).groupby(dates).sum()
    denominator = np.sqrt(centered_x.pow(2).groupby(dates).sum()
                          * centered_y.pow(2).groupby(dates).sum())
    return (numerator / denominator.where(denominator > 1e-12)).where(
        usable, 0).fillna(0).to_numpy()


def portfolio(frame: pd.DataFrame, signal: np.ndarray, cfg: Config) -> pd.DataFrame:
    if cfg.execution == "long_only":
        from .execution import long_only_portfolio
        return long_only_portfolio(frame, signal, cfg)
    raw = pd.Series(signal, index=frame.index)
    raw = raw.where(raw.groupby(frame.date).transform("std").fillna(0) > 1e-12, 0.0)
    ranks = raw.groupby(frame.date).rank(method="average", pct=True)
    centered = ranks - ranks.groupby(frame.date).transform("mean")
    scale = centered.abs().groupby(frame.date).transform("sum")
    weight = centered / scale.replace(0, np.nan)
    work = frame[["date", "asset", "target"]].assign(weight=weight.fillna(0))
    weights = work.pivot(index="date", columns="asset", values="weight").fillna(0)
    returns = work.pivot(index="date", columns="asset", values="target").fillna(0)
    gross = (weights * returns).sum(axis=1)
    drift = weights.shift(1).fillna(0) * (1 + returns.shift(1).fillna(0))
    drift = drift.div((1 + gross.shift(1).fillna(0)).clip(lower=1e-6), axis=0)
    turnover = (weights - drift).abs().sum(axis=1)
    turnover.iloc[-1] += weights.iloc[-1].abs().sum()
    net = gross - turnover * cfg.cost_bps / 10000
    return pd.DataFrame({"gross_return": gross, "turnover": turnover, "net_return": net})


def portfolio_metrics(pnl: pd.DataFrame, cfg: Config) -> dict[str, float]:
    """Economic metrics for one continuously executed portfolio, or its daily slice."""
    returns = pnl.net_return.to_numpy()
    if len(returns) < 2:
        raise ValueError('At least two portfolio observations are required')
    volatility = float(np.std(returns, ddof=1))
    rf_daily = (1 + cfg.risk_free_annual_rate) ** (1 / cfg.periods_per_year) - 1
    excess_rf = returns - rf_daily
    equity = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    result = {
        "net_mean": float(returns.mean()),
        "net_total_return": float(equity[-1] - 1),
        "annual_return": float(np.prod(1 + returns) ** (cfg.periods_per_year / len(returns)) - 1),
        "sharpe": (float(excess_rf.mean() / volatility * np.sqrt(cfg.periods_per_year))
                   if volatility > 1e-12 else 0.0),
        "risk_free_annual_rate": cfg.risk_free_annual_rate,
        "zero_volatility": volatility <= 1e-12,
        "volatility": float(volatility * np.sqrt(cfg.periods_per_year)),
        "max_drawdown": float(np.max(1 - equity / peak)),
        "turnover": float(pnl.turnover.mean()),
        "trading_days": len(returns),
    }
    if cfg.execution == "long_only":
        excess = pnl.excess_return.to_numpy()
        result.update(
            excess_mean=float(excess.mean()),
            annual_excess_return=float(excess.mean() * cfg.periods_per_year),
            information_ratio=float(excess.mean() / max(excess.std(ddof=1), 1e-12)
                                    * np.sqrt(cfg.periods_per_year)),
            cash_weight=float(pnl.cash_weight.mean()),
            stale_weight=float(pnl.stale_weight.max()),
            cost=float(pnl.cost.sum()),
            benchmark_total_return=float(np.prod(1 + pnl.benchmark_return) - 1),
            net_excess_total_return=float(equity[-1] - np.prod(1 + pnl.benchmark_return)),
        )
        benchmark = pnl.benchmark_return.to_numpy() - rf_daily
        variance = float(np.var(benchmark, ddof=1))
        beta = (float(np.cov(excess_rf, benchmark, ddof=1)[0, 1] / variance)
                if variance > 1e-12 else 0.0)
        result.update(beta=beta, alpha_annual=float(
            (excess_rf.mean() - beta * benchmark.mean()) * cfg.periods_per_year))
    return result


def metrics(frame: pd.DataFrame, signal: np.ndarray, cfg: Config,
            pnl: pd.DataFrame | None = None) -> dict[str, float]:
    rank_ic = daily_ic(frame, signal)
    pearson_ic = daily_ic(frame, signal, rank=False)
    result = portfolio_metrics(portfolio(frame, signal, cfg) if pnl is None else pnl, cfg)
    result.update(rank_ic=float(rank_ic.mean()), ic=float(pearson_ic.mean()),
                  icir=float(pearson_ic.mean() / max(np.std(pearson_ic, ddof=1), 1e-12)),
                  rank_icir=float(rank_ic.mean() / max(np.std(rank_ic, ddof=1), 1e-12)),
                  positive_ic_fraction=float((rank_ic > 0).mean()))
    return result


class Evaluator:
    def __init__(self, panel: Panel, cfg: Config):
        self.panel, self.cfg = panel, cfg
        self.audit: list[dict] = []
        self._score_cache: dict[tuple[str, str], dict] = {}
        self._env_cache: dict[str, dict[str, np.ndarray]] = {}
        self._condition_cache: dict[tuple[str, str, float, str, str], dict] = {}
        self._pnl_cache: dict[tuple[str, str], pd.DataFrame] = {}
        self._pnl_score_cache: dict[tuple[str, str], dict] = {}
        self.factor_directions: dict[str, int] = {}
        self.portfolio_evaluations = 0

    def set_factor_directions(self, directions: dict[str, int]):
        if not set(directions) <= set(self.cfg.factors) or any(v not in {-1, 1} for v in directions.values()):
            raise ValueError('Directions must be +/-1 for registered factors')
        self.factor_directions = dict(directions)
        self._env_cache.clear()
        self._score_cache.clear()
        self._pnl_cache.clear()
        self._pnl_score_cache.clear()
        self._condition_cache.clear()

    def env(self, split: str):
        if split in self._env_cache:
            return self._env_cache[split]
        env = environment(self.panel.splits[split], self.cfg)
        frame = self.panel.splits[split]
        def orient(name: str, direction: int) -> None:
            values = env[name]
            if self.cfg.terminal_normalization == 'cross_sectional_rank':
                eligible = (frame.eligible if 'eligible' in frame
                            else pd.Series(True, index=frame.index))
                series = pd.Series(values, index=frame.index).where(eligible)
                ranks = series.groupby(frame.date).rank(method='average')
                counts = series.groupby(frame.date).transform('count')
                values = (2 * (ranks - 1) / (counts - 1).where(counts > 1) - 1)
                values = values.fillna(0).to_numpy(float)
            env[name] = values * direction

        for factor, direction in self.factor_directions.items():
            orient(factor, direction)
            # Every internal implementation is another version of this same
            # economic factor, so it inherits A's frozen historical direction.
            for name in self.cfg.internal_terminal_names:
                if name.endswith(f'_{factor}'):
                    orient(name, direction)
            state = f'recent_ic_{factor}'
            if state in env:
                env[state] = env[state] * direction
        self._env_cache[split] = env
        return env

    def pnl(self, expression: str, split: str = 'explore') -> pd.DataFrame:
        self.audit.append({'split': split, 'action': 'portfolio', 'expression': expression})
        key = (split, expression)
        if key not in self._pnl_cache:
            self._pnl_cache[key] = portfolio(
                self.panel.splits[split], evaluate(expression, self.env(split)), self.cfg)
            self.portfolio_evaluations += 1
        return self._pnl_cache[key]

    def economic_score(self, expression: str, split: str = 'explore') -> dict:
        key = (split, expression)
        if key not in self._pnl_score_cache:
            self._pnl_score_cache[key] = portfolio_metrics(self.pnl(expression, split), self.cfg)
        return dict(self._pnl_score_cache[key])

    def economic_score_blocks(self, expression: str, split: str, blocks: int = 2) -> list[dict]:
        """Restart execution in consecutive date blocks for pre-test stability screening."""
        if type(blocks) is not int or blocks < 2:
            raise ValueError('blocks must be an integer of at least two')
        frame = self.panel.splits[split]
        signal = evaluate(expression, self.env(split))
        dates = frame.date.drop_duplicates().to_numpy()
        parts = []
        for selected_dates in np.array_split(dates, blocks):
            if len(selected_dates) < 2:
                raise ValueError('Insufficient dates in economic stability block')
            mask = frame.date.isin(selected_dates).to_numpy(bool)
            part = frame.loc[mask].reset_index(drop=True)
            self.audit.append({'split': split, 'action': 'score_economic_block',
                'expression': expression, 'start': str(pd.Timestamp(selected_dates[0]).date()),
                'end': str(pd.Timestamp(selected_dates[-1]).date())})
            score = portfolio_metrics(portfolio(part, signal[mask], self.cfg), self.cfg)
            score.update(start=str(pd.Timestamp(selected_dates[0]).date()),
                         end=str(pd.Timestamp(selected_dates[-1]).date()))
            self.portfolio_evaluations += 1
            parts.append(score)
        return parts

    def condition_repair(self, original, unconditional, feature, threshold, direction, split='explore'):
        """Test whether a complement helps specifically in its claimed activation state."""
        a = self.condition_expression(original, feature, threshold, 'higher', split)
        b = self.condition_expression(unconditional, feature, threshold, 'higher', split)
        if a['difference'] is None or b['difference'] is None:
            return {'fulfilled': False, 'active_gain': None, 'inactive_gain': None,
                    'difference': None, 'dates_per_group': a['dates_per_group']}
        gains = [b['high_rank_ic'] - a['high_rank_ic'], b['low_rank_ic'] - a['low_rank_ic']]
        active, inactive = gains if direction == 'higher' else gains[::-1]
        return {'active_gain': active, 'inactive_gain': inactive,
                'difference': active - inactive, 'dates_per_group': a['dates_per_group'],
                'unconditional_expression': unconditional,
                'fulfilled': bool(active >= self.cfg.min_ic_improvement
                                  and active - inactive >= self.cfg.min_ic_improvement)}

    def score(self, expression: str, split: str = "explore") -> dict:
        self.audit.append({"split": split, "action": "score", "expression": expression})
        key = (split, expression)
        if key not in self._score_cache:
            signal = evaluate(expression, self.env(split))
            self._score_cache[key] = metrics(self.panel.splits[split], signal, self.cfg,
                                              pnl=self.pnl(expression, split))
        return dict(self._score_cache[key])

    def condition_expression(self, expression: str, feature: str, threshold: float,
                             direction: str, split: str = "explore") -> dict:
        key = (expression, feature, float(threshold), direction, split)
        if key in self._condition_cache:
            return deepcopy(self._condition_cache[key])
        frame = self.panel.splits[split]
        valid = frame.get("label_valid", pd.Series(True, index=frame.index)).astype(bool)
        feature_values = pd.Series(self.env(split)[feature], index=frame.index)
        high = feature_values > threshold
        signal = evaluate(expression, self.env(split))
        values, counts = [], []
        for mask in [high, feature_values < threshold]:
            selected = (mask & valid).to_numpy(bool)
            part = frame.loc[selected].copy()
            part["__condition_signal"] = signal[selected]
            part = part[part.groupby("date").asset.transform("size") >= 5].reset_index(drop=True)
            counts.append(int(part.date.nunique()))
            values.append(float(daily_ic(
                part, part["__condition_signal"].to_numpy()).mean()) if len(part) else None)
        supported = min(counts) >= self.cfg.condition_min_dates and all(value is not None for value in values)
        difference = values[0] - values[1] if supported else None
        expected_sign = 1 if direction == "higher" else -1
        result = {
            "threshold": threshold,
            "high_rank_ic": values[0],
            "low_rank_ic": values[1],
            "dates_per_group": counts,
            "difference": difference,
            "fulfilled": bool(
                supported and difference * expected_sign > self.cfg.min_ic_improvement),
        }
        self._condition_cache[key] = result
        return deepcopy(result)
