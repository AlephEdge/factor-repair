"""Peer-conditional, A-anchored monotone payoff calibration.

Only current factor observations enter prediction.  Calibration and the small
blend selection are learned on historical, strictly settled outcomes.  The
validation argument supplies a decision boundary, never validation supervision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

KEYS = ["date", "asset"]
BLENDS = (0.0, 0.25, 0.5)
BIN_CENTERS = np.linspace(-0.9, 0.9, 10)
PSEUDO_COUNT = 1000.0


@dataclass
class PeerCurve:
    axes: tuple[str, ...]
    centers: np.ndarray
    curves: np.ndarray


@dataclass
class PeerRepair:
    factors: tuple[str, ...]
    directions: dict[str, int]
    curves: dict[str, PeerCurve]
    blends: dict[str, float]
    selections: dict = field(default_factory=dict)
    training_forecasts: pd.DataFrame | None = None


def _check(observations, factors, directions):
    if not factors or len(set(factors)) != len(factors):
        raise ValueError("Supply distinct factor names")
    if not set(KEYS + list(factors)) <= set(observations):
        raise ValueError("Missing keys or factors")
    if observations[KEYS].isna().any().any() or observations.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate keys")
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError("Explicit +/-1 factor directions are required")
    if not np.isfinite(observations[list(factors)].to_numpy(float)).all():
        raise ValueError("Nonfinite factor observations")


def _rank(values, dates, eligible):
    """Centered percentile ranks; inactive valuation rows receive zero."""
    result = pd.Series(0.0, index=values.index)
    selected = values.loc[eligible]
    groups = selected.groupby(dates.loc[eligible])
    ranks = groups.rank(method="average")
    sizes = groups.transform("size")
    result.loc[eligible] = 2.0 * (ranks - 0.5) / sizes - 1.0
    return result.to_numpy(float)


def _pava(y, weights):
    """Weighted increasing least-squares projection of ordered bin means."""
    blocks = []
    for index, (value, weight) in enumerate(zip(y, weights)):
        blocks.append([index, index + 1, float(value), float(weight)])
        while len(blocks) > 1 and blocks[-2][2] > blocks[-1][2]:
            right, left = blocks.pop(), blocks.pop()
            weight = left[3] + right[3]
            value = (left[2] * left[3] + right[2] * right[3]) / weight
            blocks.append([left[0], right[1], value, weight])
    output = np.empty(len(y))
    for start, end, value, _ in blocks:
        output[start:end] = value
    return output


def _axes(frame, focal, factors):
    """Greedy decorrelation: complementary peer axes without using outcomes."""
    candidates = [f for f in factors if f != focal]
    if not candidates:
        return ()
    corr = frame[list(factors)].corr().abs().fillna(0.0)
    selected = []
    while candidates and len(selected) < 4:
        compared = [focal] + selected
        chosen = min(candidates, key=lambda f: (float(corr.loc[f, compared].max()), f))
        selected.append(chosen)
        candidates.remove(chosen)
    return tuple(selected)


def _groups(frame, curve):
    if not curve.axes:
        return np.zeros(len(frame), dtype=int)
    x = frame[list(curve.axes)].to_numpy(float)
    distance = ((x[:, None, :] - curve.centers[None, :, :]) ** 2).sum(axis=2)
    return distance.argmin(axis=1)


def _fit_curve(observations, supervised, factor, factors, directions, seed):
    eligible = observations.get("eligible", pd.Series(True, index=observations.index))
    known = observations.loc[eligible].reset_index(drop=True)
    axes = _axes(known, factor, factors)
    if axes and len(known) >= 4:
        x = known[list(axes)].to_numpy(float)
        if len(x) > 20000:
            rng = np.random.default_rng(seed)
            x = x[np.sort(rng.choice(len(x), 20000, replace=False))]
        count = min(4, len(np.unique(x, axis=0)))
        cluster = KMeans(n_clusters=count, n_init=3, max_iter=50, random_state=seed)
        centers = cluster.fit(x).cluster_centers_
    else:
        axes, centers = (), np.empty((1, 0))
    curve = PeerCurve(axes, centers, np.zeros((len(centers), 10)))
    peers = _groups(supervised, curve)
    a = directions[factor] * supervised[factor].to_numpy(float)
    bins = np.clip(((a + 1) * 5).astype(int), 0, 9)
    y = supervised["_rank_target"].to_numpy(float)
    global_count = np.bincount(bins, minlength=10)
    global_sum = np.bincount(bins, weights=y, minlength=10)
    global_mean = global_sum / np.maximum(global_count, 1)
    for peer in range(len(centers)):
        mask = peers == peer
        count = np.bincount(bins[mask], minlength=10)
        total = np.bincount(bins[mask], weights=y[mask], minlength=10)
        weights = count + PSEUDO_COUNT
        mean = (total + PSEUDO_COUNT * global_mean) / weights
        curve.curves[peer] = _pava(mean, weights)
    return curve


def _calibrated_rank(curve, observations, factor, direction):
    a = observations[factor].to_numpy(float) * direction
    peers = _groups(observations, curve)
    payoff = np.empty(len(observations))
    for group in range(len(curve.centers)):
        mask = peers == group
        payoff[mask] = np.interp(a[mask], BIN_CENTERS, curve.curves[group])
    eligible = observations.get("eligible", pd.Series(True, index=observations.index)).astype(bool)
    return _rank(pd.Series(payoff, index=observations.index),
                 observations.date, eligible)


def _supervised(data, cutoff, start=None):
    observations = data.observations.copy()
    observations["date"] = pd.to_datetime(observations.date)
    observations = observations[observations.date < cutoff].reset_index(drop=True)
    if start is not None:
        observations = observations[observations.date >= start].reset_index(drop=True)
    frame = observations.merge(data.outcomes, on=KEYS, validate="one_to_one")
    frame["label_end"] = pd.to_datetime(frame.label_end)
    valid = frame.eligible & frame.label_valid & (frame.label_end < cutoff)
    frame = frame.loc[valid].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No strictly settled training labels")
    frame["_rank_target"] = _rank(frame.target, frame.date,
                                    pd.Series(True, index=frame.index))
    return observations, frame


def _daily_ic(observations, outcomes, scores):
    frame = observations[KEYS + ["eligible"]].merge(outcomes, on=KEYS,
                                                    validate="one_to_one")
    frame["score"] = np.asarray(scores)
    frame = frame.loc[frame.eligible & frame.label_valid].copy()
    x = frame.groupby("date").score.rank()
    y = frame.groupby("date").target.rank()
    x -= x.groupby(frame.date).transform("mean")
    y -= y.groupby(frame.date).transform("mean")
    numerator = (x * y).groupby(frame.date).sum()
    denominator = np.sqrt((x * x).groupby(frame.date).sum()
                          * (y * y).groupby(frame.date).sum())
    return (numerator / denominator.replace(0, np.nan)).fillna(0.0)


def fit(train, validation, *, factors, directions, output=None, seed=79):
    """Fit peer curves, selecting among three frozen blends on training only.

    ``train``/``validation`` are ResearchData.  Only validation observation dates
    are read.  Expanding training forecasts in the last two training calendar
    years prevent fitting and scoring the payoff curve on the same outcomes.
    """
    factors = tuple(factors)
    _check(train.observations, factors, directions)
    cutoff = pd.Timestamp(validation.observations.date.min())
    train_dates = pd.to_datetime(train.observations.date)
    years = sorted(train_dates[train_dates < cutoff].dt.year.unique())
    if len(years) < 3:
        raise ValueError("At least three training calendar years are required")
    forecast_years = years[-2:]
    forecast_tables = []
    candidate_ics = {f: {blend: [] for blend in BLENDS} for f in factors}
    with threadpool_limits(limits=1):
        for year in forecast_years:
            decision = pd.Timestamp(year=year, month=1, day=1)
            known, settled = _supervised(train, decision)
            future = train.observations.loc[train_dates.dt.year == year].reset_index(drop=True)
            future_outcomes = train.outcomes.loc[
                pd.to_datetime(train.outcomes.date).dt.year == year].copy()
            # Selection outcomes themselves must be settled before final fitting.
            future_outcomes["label_valid"] &= pd.to_datetime(future_outcomes.label_end) < cutoff
            table = future[KEYS].copy()
            for index, factor in enumerate(factors):
                curve = _fit_curve(known, settled, factor, factors, directions, seed + index * 17)
                calibrated = _calibrated_rank(curve, future, factor, directions[factor])
                a = directions[factor] * future[factor].to_numpy(float)
                for blend in BLENDS:
                    score = (1 - blend) * a + blend * calibrated
                    candidate_ics[factor][blend].append(_daily_ic(future, future_outcomes, score))
                    table[f"{factor}__{blend}"] = score
            forecast_tables.append(table)
        selections, blends = {}, {}
        for factor in factors:
            daily = {blend: pd.concat(parts).sort_index()
                     for blend, parts in candidate_ics[factor].items()}
            rows = []
            for blend in BLENDS:
                delta = daily[blend] - daily[0.0]
                quarterly = delta.groupby(delta.index.to_period("Q")).mean()
                mean = float(quarterly.mean())
                stderr = float(quarterly.std(ddof=1) / np.sqrt(len(quarterly))) if len(quarterly) > 1 else 0.0
                rows.append(dict(blend=blend, quarterly_mean_ic_gain=mean,
                                 quarterly_standard_error=stderr,
                                 objective=mean - stderr,
                                 mean_daily_rank_ic=float(daily[blend].mean())))
            selected = max(rows, key=lambda row: (row["objective"], -row["blend"]))
            blends[factor] = selected["blend"]
            selections[factor] = dict(selected_blend=selected["blend"], candidates=rows)
        known, settled = _supervised(train, cutoff)
        curves = {f: _fit_curve(known, settled, f, factors, directions, seed + index * 17)
                  for index, f in enumerate(factors)}
    forecasts = pd.concat(forecast_tables, ignore_index=True)
    chosen = forecasts[KEYS].copy()
    for factor in factors:
        chosen[factor] = forecasts[f"{factor}__{blends[factor]}"]
    model = PeerRepair(factors, {f: directions[f] for f in factors}, curves,
                       blends, selections, chosen)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "selection.json").write_text(json.dumps(dict(
            seed=seed, validation_labels_used=False,
            training_forecast_years=[int(y) for y in forecast_years],
            strict_final_label_cutoff=str(cutoff), factors=selections,
            axes={f: list(curves[f].axes) for f in factors}), indent=2))
    return model


def predict(model, observations, *, factors, directions, history=None):
    """Return oriented repaired scores for every supplied key, in input order.

    No outcomes, execution returns, or history are consulted.  The current A
    coefficient is at least one half.  Peer curves are nondecreasing in A, and
    peer membership excludes the focal A.
    """
    factors = tuple(factors)
    observations = observations.copy().reset_index(drop=True)
    observations["date"] = pd.to_datetime(observations.date)
    _check(observations, factors, directions)
    if any(f not in model.curves or directions[f] != model.directions[f] for f in factors):
        raise ValueError("Factors and orientation must match the fitted model")
    result = observations[KEYS].copy()
    for factor in factors:
        blend = model.blends[factor]
        a = observations[factor].to_numpy(float) * directions[factor]
        if blend == 0:
            result[factor] = a
        else:
            calibrated = _calibrated_rank(model.curves[factor], observations,
                                          factor, directions[factor])
            result[factor] = (1 - blend) * a + blend * calibrated
    return result
