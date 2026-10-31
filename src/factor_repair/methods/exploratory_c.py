"""Bounded one-dimensional payoff calibration of an existing factor.

The original score has a fixed unit coefficient. Only its own nonlinear payoff
shape can produce a bounded correction; no competing predictor is introduced.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.data_provider import ResearchData
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

KEYS = ["date", "asset"]
AMPLITUDES = (0.0, 0.125, 0.25)
RIDGE = 0.05
SHAPE_FLOOR = 0.02
PENALTY = 0.5


@dataclass
class Calibration:
    coefficients: tuple[float, float, float]
    denominator: float
    amplitude: float = 0.0


@dataclass
class PayoffCalibrationModel:
    calibrations: dict[str, Calibration]
    directions: dict[str, int]
    execution_settings: dict
    training_cutoff: str
    selection: dict
    seed: int


def _basis(a):
    a = np.asarray(a, dtype=float)
    return np.column_stack(((3*a*a-1)/2, (5*a**3-3*a)/2,
                            (35*a**4-30*a*a+3)/8))


def _shape(a, calibration):
    coefficients = np.asarray(calibration.coefficients)
    zero = _basis(np.array([0.0]))[0] @ coefficients
    return np.clip((_basis(a) @ coefficients-zero)/calibration.denominator,
                   -1.0, 1.0)


def _settled_table(data, cutoff):
    """Never allow a label settling on or after cutoff into shape fitting."""
    table = data.supervised(pd.Timestamp(cutoff))
    # ResearchData enforces these too; retaining explicit assertions makes the
    # contract checkable when callers implement a compatible data view.
    if not ((table.date < pd.Timestamp(cutoff)) &
            (table.label_end < pd.Timestamp(cutoff))).all():
        raise ValueError("Supervised view contains unsettled labels")
    return table


def _fit_shapes(data, cutoff, factors, directions):
    table = _settled_table(data, cutoff)
    if table.empty:
        raise ValueError("No settled eligible training labels")
    # Rank the outcome separately on each decision date: equal date weight
    # prevents large-universe days from dominating the response fit.
    y = table.groupby("date").target.rank(pct=True).to_numpy()*2-1
    counts = table.groupby("date").date.transform("size").to_numpy(float)
    weights = 1.0/counts
    weights /= weights.sum()
    grid = np.linspace(-1.0, 1.0, 1001)
    calibrations = {}
    for factor in factors:
        a = table[factor].to_numpy(float)*directions[factor]
        x = np.column_stack((np.ones(len(a)), a, _basis(a)))
        gram = x.T @ (weights[:, None]*x)
        gram += np.diag([0.0, 0.0, RIDGE, RIDGE, RIDGE])
        rhs = x.T @ (weights*y)
        coefficient = np.linalg.lstsq(gram, rhs, rcond=None)[0][2:]
        values = (_basis(grid)-_basis(np.array([0.0]))[0]) @ coefficient
        denominator = max(SHAPE_FLOOR, float(np.max(np.abs(values))))
        calibrations[factor] = Calibration(tuple(map(float, coefficient)), denominator)
    return calibrations


def _validate(factors, directions):
    factors = list(factors)
    if not factors or len(factors) != len(set(factors)):
        raise ValueError("Factors must be nonempty and unique")
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError("Explicit +1/-1 directions required")
    return factors


def _predict_calibrations(calibrations, observations, factors, directions,
                          amplitude=None):
    required = KEYS+["eligible"]+factors
    if not observations.columns.is_unique or not set(required) <= set(observations):
        raise ValueError("Observations require unique date, asset, eligibility and factors")
    if observations[KEYS].isna().any().any() or observations.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate observation keys")
    result = observations[KEYS].copy()
    mask = observations.eligible.to_numpy(bool)
    for factor in factors:
        calibration = calibrations[factor]
        a = observations[factor].to_numpy(float)*directions[factor]
        if not np.isfinite(a[mask]).all() or np.any(np.abs(a[mask]) > 1.00000001):
            raise ValueError("Expected finite stored factor ranks in [-1,1]")
        a = np.where(mask, np.clip(a, -1.0, 1.0), 0.0)
        delta = calibration.amplitude if amplitude is None else amplitude
        result[factor] = np.where(mask, a+delta*_shape(a, calibration), 0.0)
    return result


def predict(model, observations, *, factors, directions, history=None):
    """Pure rowwise map: outcomes and history, including future rows, are unused."""
    factors = _validate(factors, directions)
    if any(model.directions.get(f) != directions[f] for f in factors):
        raise ValueError("Prediction directions differ from the fitted model")
    if not set(factors) <= set(model.calibrations):
        raise ValueError("Prediction factor was not fitted")
    return _predict_calibrations(model.calibrations, observations, factors, directions)


def fit(train, validation, *, factors, directions, output, seed):
    """Fit the frozen family, selecting on 2020-22 OOF net execution only.

    ``validation`` supplies only its first observation date as a fitting cutoff.
    Its outcomes and execution records are never read or used in selection.
    """
    factors = _validate(factors, directions)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp(validation.observations.date.min())
    train_dates = pd.to_datetime(train.observations.date)
    if train_dates.min().year < 2019 or train_dates.max().year > 2022:
        raise ValueError("Frozen development fit permits only 2019-2022")
    if cutoff.year != 2023 or train_dates.max() >= cutoff:
        raise ValueError("Expected separate 2023 validation observations")
    supplied = train.provenance.get('execution_settings')
    if supplied is None:
        raise ValueError('Supply common execution_settings in training provenance')
    settings = supplied if isinstance(supplied, ExecutionSettings) else ExecutionSettings(**supplied)
    execution_settings = asdict(settings)
    pieces = {amplitude: [] for amplitude in AMPLITUDES}
    for year in (2020, 2021, 2022):
        boundary = pd.Timestamp(year=year, month=1, day=1)
        calibrations = _fit_shapes(train, boundary, factors, directions)
        observation = train.observations.loc[train_dates.dt.year == year]
        for amplitude in AMPLITUDES:
            pieces[amplitude].append(_predict_calibrations(
                calibrations, observation, factors, directions, amplitude))
    candidate_signals = {}
    for amplitude in AMPLITUDES:
        frame = pd.concat(pieces[amplitude], ignore_index=True)
        for factor in factors:
            candidate_signals[f"{factor}|{amplitude}"] = frame[KEYS+[factor]]
    # Keep complete valuation dates and exclude any date with a label that has
    # not settled before validation, irrespective of individual label validity.
    ends = train.outcomes.groupby("date").label_end.max()
    allowed_dates = ends[(ends < cutoff) & (ends.index.year >= 2020)].index
    execution = train.execution[train.execution.date.isin(allowed_dates)]
    candidate_signals = {name: frame[frame.date.isin(allowed_dates)]
                         for name, frame in candidate_signals.items()}
    evaluation = evaluate_signals(execution, candidate_signals, settings,
                                  prediction_diagnostics=False)
    account = evaluation.daily.pivot(index="date", columns="method", values="net_return")
    selection, chosen = {}, {}
    for factor in factors:
        baseline = account[f"{factor}|0.0"]
        best_amplitude, best_score = 0.0, 0.0
        records = []
        for amplitude in AMPLITUDES:
            gain = account[f"{factor}|{amplitude}"]-baseline
            quarter = gain.groupby(gain.index.to_period("Q")).mean()
            mean = float(quarter.mean())
            standard_error = float(quarter.std(ddof=1)/np.sqrt(len(quarter)))
            score = mean-PENALTY*standard_error
            records.append(dict(amplitude=amplitude, score=score,
                mean_quarter_daily_gain=mean, quarter_standard_error=standard_error,
                positive_quarters=int((quarter > 0).sum()), quarters=len(quarter)))
            if score > best_score:
                best_amplitude, best_score = amplitude, score
        chosen[factor] = best_amplitude
        selection[factor] = dict(amplitude=best_amplitude, score=best_score,
                                  candidates=records)
    calibrations = _fit_shapes(train, cutoff, factors, directions)
    for factor in factors:
        calibrations[factor].amplitude = chosen[factor]
    model = PayoffCalibrationModel(calibrations, {f: directions[f] for f in factors},
        execution_settings, str(cutoff), selection, int(seed))
    (output/"selection.json").write_text(json.dumps(dict(
        family="bounded own-factor nonlinear payoff calibration",
        amplitudes=AMPLITUDES, ridge=RIDGE, shape_floor=SHAPE_FLOOR,
        selection_penalty=PENALTY, folds=[2020, 2021, 2022],
        execution_settings=execution_settings, training_cutoff=str(cutoff),
        seed=int(seed), factors=selection), indent=2))
    evaluation.performance.to_csv(output/"training_candidate_performance.csv", index=False)
    evaluation.daily.to_parquet(output/"training_candidate_daily.parquet", index=False)
    # An honest OOF training table for the selected family and original scores.
    original = pd.concat(pieces[0.0], ignore_index=True)
    selected = original[KEYS].copy()
    for factor in factors:
        selected[factor] = pd.concat(pieces[chosen[factor]], ignore_index=True)[factor]
    original.to_parquet(output/"training_original_oof.parquet", index=False)
    selected.to_parquet(output/"training_selected_oof.parquet", index=False)
    with (output/"model.pkl").open("wb") as stream:
        pickle.dump(model, stream)
    return model
