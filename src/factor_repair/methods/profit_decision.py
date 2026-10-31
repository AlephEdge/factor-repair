"""Profit fitting of the original six-term bounded decision residual.

Only the fitting window, coefficient search and component masks differ from
``decision_focused``.  The emitted score still has at most six coefficients,
the original three inputs and the original 0.25 residual amplitude.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from factor_repair.data_provider import ResearchData
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

TERMS = ("l", "v", "z*l", "z*v", "z*q", "l*v")
AMPLITUDE = 0.25


def settings_grid():
    """The complete, fixed initial budget: twelve development settings."""
    settings = [dict(name="identity", search="identity", lookback_quarters=2),
                dict(name="original_method5", search="original", lookback_quarters=0),
                dict(name="full_2q", search="sobol", lookback_quarters=2)]
    settings.extend(dict(name="omit_" + str(i), search="sobol", lookback_quarters=2,
                         omit=[i]) for i in range(6))
    settings.extend([dict(name="full_4q", search="sobol", lookback_quarters=4),
                     dict(name="half_2q", search="sobol", lookback_quarters=2,
                          coefficient_multiplier=0.5),
                     dict(name="singleton_2q", search="singleton", lookback_quarters=2)])
    return settings


def coefficient_candidates(params, seed=7):
    search = params.get("search", "sobol")
    if search == "identity":
        values = np.zeros((1, 6))
    elif search == "singleton":
        # z*q alone is strictly monotone at |theta|<=1: ds/dz>=1-.25*3.
        # It cannot change a rank-based account, so omit that duplicate.
        values = [np.zeros(6)]
        for i in (0, 1, 2, 3, 5):
            for sign in (-1.0, 1.0):
                value = np.zeros(6)
                value[i] = sign
                values.append(value)
        values = np.asarray(values)
    else:
        values = np.vstack([np.zeros(6),
            qmc.Sobol(6, scramble=True, seed=seed).random_base2(4) * 4 - 2])
    values = values * float(params.get("coefficient_multiplier", 1.0))
    for i in params.get("omit", []):
        if type(i) is not int or not 0 <= i < 6:
            raise ValueError("Component mask must use indices from 0 through 5")
        values[:, i] = 0.0
    return np.unique(values, axis=0) if search == "identity" else values


def _score(observations, factors, directions, theta, scale):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (6,) or not np.isfinite(theta).all():
        raise ValueError("Exactly six finite coefficient slots are required")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The historical regime scale must be positive")
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError("Explicit factor directions are required")
    z = observations[factors].to_numpy(float) * np.asarray([directions[f] for f in factors])
    l = observations.liquidity.to_numpy(float)[:, None]
    v = observations.volatility.to_numpy(float)[:, None]
    q = np.clip(observations.regime.to_numpy(float) / scale, -3, 3)[:, None]
    residual = (theta[0]*l + theta[1]*v + theta[2]*z*l + theta[3]*z*v
                + theta[4]*z*q + theta[5]*l*v)
    values = z + AMPLITUDE*np.tanh(residual)
    return pd.concat([observations[["date", "asset"]].reset_index(drop=True),
                      pd.DataFrame(values.astype("float32"), columns=factors)], axis=1)


def _subset(data, mask):
    dates = pd.Index(data.observations.loc[mask, "date"].unique())
    obs = data.observations.loc[mask].reset_index(drop=True)
    if obs.empty:
        raise ValueError("No settled fitting observations")
    return ResearchData(data.market, obs,
        data.outcomes[data.outcomes.date.isin(dates)].reset_index(drop=True),
        data.execution[data.execution.date.isin(dates)].reset_index(drop=True),
        dict(data.factors), dict(data.features),
        dict(data.provenance, actual_start=str(obs.date.min().date()),
             actual_end=str(obs.date.max().date()), rows=len(obs)))


def settled_history(history, cutoff, start=None):
    """A decision sees only whole dates whose marks settled strictly earlier."""
    cutoff = pd.Timestamp(cutoff)
    ends = pd.to_datetime(history.outcomes.label_end)
    settled = (ends < cutoff).groupby(history.outcomes.date).all()
    dates = settled[settled].index
    mask = (history.observations.date < cutoff) & history.observations.date.isin(dates)
    if start is not None:
        mask &= history.observations.date >= pd.Timestamp(start)
    return _subset(history, mask)


def _scale(data):
    values = data.observations.loc[data.observations.eligible, "regime"].to_numpy(float)
    return max(float(np.std(values)), 1e-6)


def _fingerprint(data, theta, scale, factors, directions, settings):
    digest = hashlib.sha256()
    for frame in (data.observations[["date", "asset", "eligible", *factors,
                                     "liquidity", "volatility", "regime"]], data.execution):
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    digest.update(json.dumps(dict(theta=np.asarray(theta).tolist(), scale=scale,
        directions={f: directions[f] for f in factors}, settings=asdict(settings),
        version=1), sort_keys=True).encode())
    return digest.hexdigest()


def _evaluate(data, theta, scale, factors, directions, settings, cache=None):
    key = _fingerprint(data, theta, scale, factors, directions, settings) if cache else None
    path = Path(cache) / (key + ".csv.gz") if cache else None
    if path is not None and path.exists():
        try:
            existing = pd.read_csv(path, parse_dates=["date"])
            if (len(existing) == data.execution.date.nunique()
                    and set(existing.date) == set(data.execution.date)
                    and np.isfinite(existing.net_return).all()):
                return existing
        except (OSError, EOFError, ValueError):
            pass
        path.unlink(missing_ok=True)
    table = _score(data.observations, factors, directions, theta, scale)
    result = evaluate_signals(data.execution, {"candidate": table}, settings,
                              prediction_diagnostics=False)
    daily = result.daily.drop(columns="method")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        daily.to_csv(path, index=False, compression="gzip")
    return daily


def _log_return(daily):
    return float(np.log1p(daily.net_return.to_numpy(float)).sum())


def fit(history, *, cutoff, factors, directions, params, output=None, seed=7):
    """Select no more than six coefficients using only settled past executions.

    ``params`` is fixed by the eight-origin 2022--2023 development replay.
    For the original control, use the original 17-candidate train shortlist
    followed by the last completed quarter's validation.  Other settings fit
    to two or four recent completed quarters, recording each short quarter's
    executed log return, and refit on that available recent window at every
    operational quarter.  Target labels and permutation metrics are unused.
    """
    cutoff = pd.Timestamp(cutoff)
    data = settled_history(history, cutoff)
    settings_dict = params.get("execution_settings", history.provenance.get("execution_settings"))
    if settings_dict is None:
        raise ValueError("Supply the common execution_settings in history provenance or params")
    settings = ExecutionSettings(**settings_dict)
    dest = Path(output) if output is not None else None
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
    cache = params.get("cache")
    search = params.get("search", "sobol")
    candidates = coefficient_candidates(params, seed)
    rows = []
    if search == "original":
        split = (cutoff.to_period("Q") - 1).start_time
        train = _subset(data, data.observations.date < split)
        validation = _subset(data, data.observations.date >= split)
        scale = _scale(train)
        # Match the source control's additional per-subwindow settlement tail:
        # its _objective(... settled_through=actual_end) omits an end date
        # whose following opening is beyond that same subwindow's final day.
        train_evaluation = settled_history(train,
            pd.Timestamp(train.provenance["actual_end"]) + pd.Timedelta(nanoseconds=1))
        validation_evaluation = settled_history(validation,
            pd.Timestamp(validation.provenance["actual_end"]) + pd.Timedelta(nanoseconds=1))
        for i, theta in enumerate(candidates):
            daily = _evaluate(train_evaluation, theta, scale, factors, directions, settings, cache)
            rows.append(dict(candidate=i, train_log_return=_log_return(daily)))
        shortlist = sorted(set([0, *sorted(range(len(rows)),
            key=lambda i: (-rows[i]["train_log_return"], i))[:4]]))
        for i in shortlist:
            daily = _evaluate(validation_evaluation, candidates[i], scale, factors, directions, settings, cache)
            rows[i]["fit_log_return"] = _log_return(daily)
        selected = max(shortlist, key=lambda i: (rows[i]["fit_log_return"], -i))
        fitting_start = train.observations.date.min()
    else:
        start = (cutoff.to_period("Q") - int(params.get("lookback_quarters", 2))).start_time
        recent = _subset(data, data.observations.date >= start)
        scale = _scale(recent)
        fitting_start = recent.observations.date.min()
        for i, theta in enumerate(candidates):
            daily = _evaluate(recent, theta, scale, factors, directions, settings, cache)
            row = dict(candidate=i, fit_log_return=_log_return(daily))
            for quarter, values in daily.groupby(daily.date.dt.to_period("Q")):
                row["log_return_" + str(quarter)] = _log_return(values)
            rows.append(row)
        selected = max(range(len(rows)), key=lambda i: (rows[i]["fit_log_return"], -i))
    theta = candidates[selected]
    model = dict(theta=theta.tolist(), scale=scale, selected=int(selected),
        cutoff=str(cutoff.date()), params={k: v for k, v in params.items()
            if k not in ("cache", "execution_settings")}, seed=seed,
        coefficient_slots=6, active_coefficients=int(np.count_nonzero(theta)),
        amplitude=AMPLITUDE, factors=list(factors),
        directions={f: int(directions[f]) for f in factors},
        fitting_start=str(pd.Timestamp(fitting_start).date()),
        fitting_end=data.provenance["actual_end"],
        expression="z + .25*tanh(theta dot [l,v,z*l,z*v,z*q,l*v])")
    if dest is not None:
        for row, value in zip(rows, candidates):
            row.update({"theta" + str(i): float(t) for i, t in enumerate(value)})
        pd.DataFrame(rows).to_csv(dest / "search.csv", index=False)
        (dest / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    return model


def predict(model, observations, *, factors, directions, history=None):
    """One quarter's scores; the coordinator controls causal quarterly refits."""
    if list(factors) != model.get("factors", list(factors)):
        raise ValueError("Factors must match the fit")
    if any(directions[f] != model.get("directions", directions)[f] for f in factors):
        raise ValueError("Directions must match the fit")
    return _score(observations, factors, directions, model["theta"], model["scale"])
