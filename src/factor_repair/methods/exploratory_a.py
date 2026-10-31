"""Bounded cross-sectional removal of liquidity/volatility exposure from A.

The prediction map is homogeneous in the original factor and never estimates
returns from the nuisance observations. One global removal strength is selected
on 2019--2022, then one frozen candidate is confirmed or rejected on 2023.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from factor_repair.data_provider import DataProvider
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

KEYS = ["date", "asset"]
STRENGTHS = (0.0, 0.25, 0.5, 0.75)
RIDGE = 0.1


@dataclass(frozen=True)
class StyleDecontamination:
    rho: float
    selected_rho: float
    factors: tuple[str, ...]
    directions: dict[str, int]
    accepted: bool
    execution_settings: dict
    report: dict


def _check(observations, factors, directions):
    factors = list(factors)
    required = KEYS + ["eligible", "liquidity", "volatility"] + factors
    if len(set(factors)) != len(factors) or not factors:
        raise ValueError("Supply unique factor names")
    if not set(required) <= set(observations):
        raise ValueError("Prediction needs keys, eligibility, liquidity, volatility and factors")
    if observations[KEYS].isna().any().any() or observations.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate prediction keys")
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError("Explicit factor directions are required")
    if not observations.eligible.isin([True, False, 0, 1]).all():
        raise ValueError("Eligibility must be a pre-decision indicator")
    if not np.isfinite(observations[["liquidity", "volatility"] + factors].to_numpy(float)).all():
        raise ValueError("Prediction observations must be finite")
    return factors


def _raw_signals(observations, *, factors, directions, rho):
    factors = _check(observations, factors, directions)
    if rho not in STRENGTHS:
        raise ValueError("Repair strength is outside the frozen family")
    result = observations[KEYS].copy()
    original = observations[factors].to_numpy(float) * np.array([directions[f] for f in factors])
    repaired = original.copy()
    if rho:
        # Only decision-observable fields are selected, regardless of any extra
        # label columns the caller may have attached to the observations.
        eligible = observations.eligible.to_numpy(bool)
        liquidity = observations.liquidity.to_numpy(float)
        volatility = observations.volatility.to_numpy(float)
        basis = np.column_stack((liquidity, volatility, liquidity * volatility,
                                 liquidity ** 2, volatility ** 2))
        for positions in observations.groupby("date", sort=False).indices.values():
            fit_positions = positions[eligible[positions]]
            if len(fit_positions) < 2:
                continue
            current = basis[fit_positions]
            center, scale = current.mean(axis=0), current.std(axis=0)
            scale[scale < 1e-12] = 1.0
            z = (current - center) / scale
            a = original[fit_positions]
            a = a - a.mean(axis=0)
            coefficient = np.linalg.solve(z.T @ z + RIDGE * len(z) * np.eye(z.shape[1]), z.T @ a)
            repaired[positions] -= rho * ((basis[positions] - center) / scale) @ coefficient
    result[factors] = repaired
    return result


def predict(model, observations, *, factors, directions, history=None):
    """Return one repaired signal per original factor, preserving exact rows.

    History is deliberately unused: the map only requires each current
    cross-section, so appending future observations or outcomes to history has
    no effect. No outcome-dependent eligibility filtering occurs here.
    """
    factors = list(factors)
    if any(f not in model.factors or directions.get(f) != model.directions[f] for f in factors):
        raise ValueError("Prediction factors and directions must match the fitted model")
    return _raw_signals(observations, factors=factors, directions=directions, rho=model.rho)


def _settled_inputs(data, start, end, cutoff):
    """Keep complete valuation cross-sections whose every outcome is settled."""
    start, end, cutoff = map(pd.Timestamp, (start, end, cutoff))
    ends = data.outcomes.assign(label_end=pd.to_datetime(data.outcomes.label_end)).groupby("date").label_end.max()
    dates = ends.index[(ends < cutoff) & (ends.index >= start) & (ends.index <= end)]
    observations = data.observations[data.observations.date.isin(dates)].copy()
    execution = data.execution[data.execution.date.isin(dates)].copy()
    outcomes = data.outcomes[data.outcomes.date.isin(dates)].copy()
    if observations.empty:
        raise ValueError("No complete settled dates in the permitted development split")
    return observations, execution, outcomes


def _evaluate(data, factors, directions, settings, strengths, split):
    if split == "train":
        start, end, cutoff = "2019-01-01", "2022-12-31", "2023-01-01"
    elif split == "validation":
        start, end, cutoff = "2023-01-01", "2023-12-31", "2024-01-01"
    else:
        raise ValueError("Only frozen train and validation splits are permitted")
    observations, execution, outcomes = _settled_inputs(data, start, end, cutoff)
    signals = {str(rho): _raw_signals(observations, factors=factors, directions=directions, rho=rho)
               for rho in strengths}
    result = evaluate_signals(execution, signals, settings, outcomes=outcomes)
    return result, observations


def _selection(daily):
    """Conservative yearly-block economic selection, with a baseline fallback."""
    daily = daily.copy()
    daily["year"] = pd.to_datetime(daily.date).dt.year
    annual = daily.assign(log_growth=np.log1p(daily.net_return)).groupby(["method", "year"]).log_growth.sum().unstack(0)
    if len(annual) != 4 or set(annual.index) != {2019, 2020, 2021, 2022}:
        raise ValueError("Selection requires all four permitted training years")
    rows = []
    selected, best = 0.0, 0.0
    for rho in STRENGTHS:
        improvement = annual[str(rho)] - annual["0.0"]
        mean = float(improvement.mean())
        se = float(improvement.std(ddof=1) / np.sqrt(len(improvement)))
        score = mean - se
        rows.append(dict(rho=rho, mean_annual_log_gain=mean, annual_log_gain_se=se,
                         conservative_score=score,
                         annual_log_gains={str(k): float(v) for k, v in improvement.items()}))
        if score > best + 1e-12:
            selected, best = rho, score
    return selected, rows


def _records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def fit(train, validation, *, factors, directions, output, seed=7):
    """Run exactly one frozen finite development round and return a pickleable model."""
    factors = list(factors)
    if train.market != "nasdaq100" or validation.market != "nasdaq100":
        raise ValueError("Development is restricted to Nasdaq100")
    _check(train.observations, factors, directions)
    _check(validation.observations, factors, directions)
    provider = DataProvider()
    settings = ExecutionSettings.from_plan(provider.plan, "nasdaq100")
    # Dataclasses.asdict of this exact settings object is persisted for audit.
    train_result, train_obs = _evaluate(train, factors, directions, settings, STRENGTHS, "train")
    selected, selection = _selection(train_result.daily)
    validation_strengths = (0.0, selected) if selected else (0.0,)
    val_result, val_obs = _evaluate(validation, factors, directions, settings, validation_strengths, "validation")
    accepted = False
    if selected:
        metrics = val_result.performance.set_index("method")
        accepted = bool(metrics.loc[str(selected), "net_total_return"] > metrics.loc["0.0", "net_total_return"]
                        and metrics.loc[str(selected), "sharpe"] > metrics.loc["0.0", "sharpe"])
    report = dict(
        method="bounded_liquidity_volatility_decontamination", seed=int(seed),
        frozen_family=dict(strengths=STRENGTHS, ridge=RIDGE,
                           basis=["liquidity", "volatility", "liquidity*volatility", "liquidity^2", "volatility^2"]),
        training_selection=selection, selected_rho=selected, deployed_rho=selected if accepted else 0.0,
        accepted=accepted, execution_settings=asdict(settings),
        train_performance=_records(train_result.performance), train_prediction=_records(train_result.prediction),
        validation_performance=_records(val_result.performance), validation_prediction=_records(val_result.prediction),
        training_dates=[str(train_obs.date.min().date()), str(train_obs.date.max().date())],
        validation_dates=[str(val_obs.date.min().date()), str(val_obs.date.max().date())],
        train_provenance=train.provenance, validation_provenance=validation.provenance,
        limitations=["One development market and one validation year; not external confirmation.",
                     "Stored common-panel membership and vendor limitations apply.",
                     "Liquidity/volatility may contain intended factor information as well as nuisance exposure."])
    model = StyleDecontamination(selected if accepted else 0.0, selected, tuple(factors),
                                 {f: int(directions[f]) for f in factors}, accepted, asdict(settings), report)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "fit_summary.json").write_text(json.dumps(report, indent=2))
    with (output / "model.pkl").open("wb") as stream:
        pickle.dump(model, stream)
    train_result.daily.to_csv(output / "train_daily.csv", index=False)
    val_result.daily.to_csv(output / "validation_daily.csv", index=False)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/independent_directions/a/development")
    args = parser.parse_args()
    provider = DataProvider()
    root = provider.root
    directions = json.loads((root / "runs/unified_six_markets/factor_directions.json").read_text())["directions"]
    train = provider.load("nasdaq100", start="2019-01-01", end="2022-12-31")
    validation = provider.load("nasdaq100", start="2023-01-01", end="2023-12-31")
    model = fit(train, validation, factors=list(provider.factors), directions=directions, output=args.output)
    print(json.dumps(dict(selected_rho=model.selected_rho, deployed_rho=model.rho, accepted=model.accepted), indent=2))


if __name__ == "__main__":
    main()
