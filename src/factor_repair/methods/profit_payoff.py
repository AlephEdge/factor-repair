"""Profit-selected one-dimensional calibration of each original factor.

Only a factor's own stored rank enters its correction. The original oriented
score retains a unit coefficient. Settings are selected by execution returns
on short, chronological development folds, then the shape is fitted again on
all settled observations in the selected recent window.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

KEYS = ["date", "asset"]
DEVELOPMENT_END = pd.Timestamp("2024-01-01")
KNOTS = np.linspace(-1., 1., 13)


@dataclass(frozen=True)
class Settings:
    target: str = "return"
    months: int = 24
    amplitude: float = 0.5
    smoothness: float = 0.02

    def __post_init__(self):
        if self.target not in ("return", "rank"):
            raise ValueError("Unknown payoff target")
        if self.months not in (12, 24) or self.amplitude not in (0., 0.5, 1.):
            raise ValueError("Settings outside the frozen coarse family")
        if self.smoothness != 0.02:
            raise ValueError("Smoothness is frozen")

    @property
    def key(self):
        return f"{self.target}_m{self.months}_a{self.amplitude:g}"


CANDIDATES = tuple(Settings(target, months, amplitude)
    for target in ("return", "rank") for months in (12, 24)
    for amplitude in (0.5, 1.))
IDENTITY = Settings(amplitude=0.)


@dataclass
class PayoffModel:
    corrections: dict[str, tuple[float, ...]]
    directions: dict[str, int]
    settings: Settings
    training_cutoff: str
    execution_settings: dict
    selection: dict
    seed: int
    per_factor_settings: dict[str, Settings] | None = None


def _validate(factors, directions):
    factors = list(factors)
    if not factors or len(factors) != len(set(factors)):
        raise ValueError("Factors must be nonempty and unique")
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError("Explicit +1/-1 factor directions required")
    return factors


def fit_shape(data, cutoff, *, factors, directions, settings, seed=0):
    factors = _validate(factors, directions)
    cutoff = pd.Timestamp(cutoff)
    start = max(pd.Timestamp("2019-01-01"), cutoff-pd.DateOffset(months=settings.months))
    table = data.supervised(cutoff, start=start)
    if table.empty:
        raise ValueError("No settled eligible labels in the selected recent window")
    if not ((table.date < cutoff) & (table.label_end < cutoff) & (table.date >= start)).all():
        raise ValueError("Training view includes an unsettled or out-of-window label")
    if table.date.min() < pd.Timestamp("2019-01-01"):
        raise ValueError("History before 2019 is not permitted")
    count = table.groupby("date").date.transform("size").to_numpy(float)
    weight = 1./count
    weight /= weight.sum()
    if settings.target == "rank":
        y = table.groupby("date").target.rank(pct=True).to_numpy()*2.-1.
    else:
        # A clipped monetary payoff learns returns, rather than rank agreement.
        # Remove the same-day market movement, which cannot inform stock order.
        y = table.target.clip(-0.1, 0.1)
        y = (y-y.groupby(table.date).transform("mean")).to_numpy()
    second = np.diff(np.eye(len(KNOTS)), n=2, axis=0)
    penalty = settings.smoothness*(second.T@second)
    corrections = {}
    for factor in factors:
        a = table[factor].to_numpy(float)*directions[factor]
        if not np.isfinite(a).all() or np.any(np.abs(a) > 1.00000001):
            raise ValueError("Expected stored original factor ranks in [-1,1]")
        # Linear hat basis: the complete learner remains a univariate map of A.
        location = np.clip((a+1.)*(len(KNOTS)-1)/2., 0., len(KNOTS)-1.)
        left = np.minimum(location.astype(int), len(KNOTS)-2)
        fraction = location-left
        basis = np.zeros((len(a), len(KNOTS)))
        basis[np.arange(len(a)), left] = 1.-fraction
        basis[np.arange(len(a)), left+1] = fraction
        gram = basis.T@(weight[:, None]*basis)
        fitted = np.linalg.solve(gram+penalty+np.eye(len(KNOTS))*1e-8,
                                 basis.T@(weight*y))
        # Remove the estimated intercept and slope: only payoff curvature can
        # change the unit-coefficient original factor.
        linear = np.column_stack((np.ones(len(KNOTS)), KNOTS))
        residual = fitted-linear@np.linalg.lstsq(linear, fitted, rcond=None)[0]
        residual -= np.interp(0., KNOTS, residual)
        denominator = max(float(np.max(np.abs(residual))), 1e-12)
        corrections[factor] = tuple(map(float, residual/denominator))
    supplied = data.provenance.get("execution_settings", {})
    supplied = asdict(supplied) if isinstance(supplied, ExecutionSettings) else supplied
    return PayoffModel(corrections, {f: directions[f] for f in factors}, settings,
                       str(cutoff), supplied, {}, int(seed))


def predict(model, observations, *, factors, directions, history=None):
    """Pure keyed rowwise map; outcomes, auxiliary inputs and history unused."""
    factors = _validate(factors, directions)
    required = KEYS+["eligible"]+factors
    if not observations.columns.is_unique or not set(required) <= set(observations):
        raise ValueError("Prediction requires original factors, eligibility and keys")
    if observations[KEYS].isna().any().any() or observations.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate prediction keys")
    result = observations[KEYS].copy()
    mask = observations.eligible.to_numpy(bool)
    for factor in factors:
        if model.directions.get(factor) != directions[factor]:
            raise ValueError("Prediction directions differ from fitted directions")
        a = observations[factor].to_numpy(float)*directions[factor]
        if not np.isfinite(a[mask]).all() or np.any(np.abs(a[mask]) > 1.00000001):
            raise ValueError("Expected finite original factor ranks in [-1,1]")
        a = np.where(mask, np.clip(a, -1., 1.), 0.)
        correction = np.interp(a, KNOTS, model.corrections[factor])
        settings = (model.per_factor_settings or {}).get(factor, model.settings)
        result[factor] = np.where(mask, a+settings.amplitude*correction, 0.)
    return result


def rolling_signals(data, *, factors, directions, settings, seed=0,
                    start="2022-01-01", end="2023-12-31"):
    """Quarterly refits, with strict settlement at each quarter's first day."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < pd.Timestamp("2020-01-01") or end >= DEVELOPMENT_END:
        raise ValueError("Rolling selection requires development-only dates")
    pieces = []
    for quarter in pd.period_range(start, end, freq="Q"):
        boundary = quarter.start_time
        observations = data.observations.loc[(data.observations.date >= boundary) &
            (data.observations.date <= min(end, quarter.end_time))]
        if observations.empty:
            continue
        model = fit_shape(data, boundary, factors=factors, directions=directions,
                          settings=settings, seed=seed)
        pieces.append(predict(model, observations, factors=factors, directions=directions))
    if not pieces:
        raise ValueError("No rolling development observations")
    return pd.concat(pieces, ignore_index=True)


def fit(history, *, cutoff, factors, directions, params, output=None, seed=7):
    """Refit frozen parameters on settled local history at a decision cutoff.

    This adapter supports forward quarterly refitting. Parameter selection is a
    separate development-only operation in search_profit_payoff.py.
    """
    factors = _validate(factors, directions)
    per_factor = params.get("per_factor") if isinstance(params, dict) else None
    settings = (IDENTITY if per_factor is not None else
                params if isinstance(params, Settings) else Settings(**params))
    cutoff = pd.Timestamp(cutoff)
    if history.observations.date.min() < pd.Timestamp("2019-01-01"):
        raise ValueError("Training observations before 2019 are not permitted")
    if (history.observations.date >= cutoff).any():
        raise ValueError("History observations must strictly precede cutoff")
    supplied = history.provenance.get("execution_settings")
    if supplied is None:
        raise ValueError("Supply common execution_settings in training provenance")
    execution = supplied if isinstance(supplied, ExecutionSettings) else ExecutionSettings(**supplied)
    if per_factor is None:
        model = fit_shape(history, cutoff, factors=factors, directions=directions,
                          settings=settings, seed=seed)
    else:
        if not set(factors) <= set(per_factor):
            raise ValueError("Frozen per-factor parameters do not cover requested factors")
        selected = {factor: (per_factor[factor] if isinstance(per_factor[factor], Settings)
                            else Settings(**per_factor[factor])) for factor in factors}
        corrections = {}
        for key in sorted({value.key for value in selected.values()}):
            group = [factor for factor in factors if selected[factor].key == key]
            local = fit_shape(history, cutoff, factors=group, directions=directions,
                              settings=selected[group[0]], seed=seed)
            corrections.update(local.corrections)
        model = PayoffModel(corrections, {f: directions[f] for f in factors}, IDENTITY,
            str(cutoff), asdict(execution), {}, int(seed), selected)
    model.selection = {"objective": "after-cost compounded 41-sleeve returns",
        "parameters": ({"per_factor": {f: asdict(v) for f, v in model.per_factor_settings.items()}}
                       if model.per_factor_settings else asdict(settings)),
        "unit_original_coefficient": 1.,
        "max_bounded_correction": (max(s.amplitude for s in model.per_factor_settings.values())
                                   if model.per_factor_settings else settings.amplitude),
        "window_start": str(max(pd.Timestamp("2019-01-01"),
            cutoff-pd.DateOffset(months=settings.months)).date())}
    if model.per_factor_settings:
        model.selection["window_start_by_factor"] = {
            factor: str(max(pd.Timestamp("2019-01-01"),
                cutoff-pd.DateOffset(months=value.months)).date())
            for factor, value in model.per_factor_settings.items()}
        model.selection.pop("window_start")
    model.execution_settings = asdict(execution)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output/"selection.json").write_text(json.dumps(model.selection, indent=2))
        with (output/"model.pkl").open("wb") as stream:
            pickle.dump(model, stream)
    return model


def source_hashes(root):
    paths = ["src/factor_repair/methods/profit_payoff.py",
             "src/factor_repair/methods/exploratory_c.py",
             "src/factor_repair/data_provider.py", "src/factor_repair/signal_evaluation.py",
             "src/factor_repair/execution.py", "scripts/search_profit_payoff.py",
             "tests/test_profit_payoff.py"]
    return {name: hashlib.sha256((Path(root)/name).read_bytes()).hexdigest() for name in paths}
