"""Finite, profit-selected nonlinear calibration using only each factor's score.

Every score is A + g(A), with A's coefficient fixed at one and |g| <= 1.
The two fixed upper-tail folds change ranks; no positive rescaling is fitted.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

KEYS = ["date", "asset"]
MAPS = {"identity": (1.0, 0.0), "fold50": (0.5, 2.0), "fold75": (0.75, 4.0)}
FAMILIES = {"identity": ("identity",), "single": ("identity", "fold50"),
            "dual": ("identity", "fold50", "fold75")}
LOOKBACK_DATES = 504


@dataclass
class ExactPayoffModel:
    choices: dict[str, str]
    candidate_returns: dict[str, dict[str, float]]
    directions: dict[str, int]
    family: str
    cutoff: str
    causal: dict
    execution_settings: dict
    seed: int


def _validate(factors, directions):
    factors = list(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError("Factors must be nonempty and unique")
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError("Explicit factor directions required")
    return factors


def transform(a, name):
    knot, slope = MAPS[name]
    a = np.asarray(a, dtype=float)
    return a - np.clip(slope * np.maximum(a-knot, 0.0), 0.0, 1.0)


def model_for_family(model, family):
    if family not in FAMILIES:
        raise ValueError("Unknown fixed family")
    # Candidate order makes exact ties resolve to the simpler map.
    choices = {f: max(FAMILIES[family], key=lambda name: scores[name])
               for f, scores in model.candidate_returns.items()}
    return replace(model, choices=choices, family=family)


def predict(model, observations, *, factors, directions, history=None):
    factors = _validate(factors, directions)
    required = KEYS + ["eligible"] + factors
    if not observations.columns.is_unique or not set(required) <= set(observations):
        raise ValueError("Observations require unique keys, eligibility and factors")
    if observations[KEYS].isna().any().any() or observations.duplicated(KEYS).any():
        raise ValueError("Invalid observation keys")
    if any(model.directions.get(f) != directions[f] for f in factors):
        raise ValueError("Prediction directions differ from model")
    result = observations[KEYS].copy()
    eligible = observations.eligible.to_numpy(bool)
    for factor in factors:
        a = observations[factor].to_numpy(float) * directions[factor]
        if not np.isfinite(a[eligible]).all() or (np.abs(a[eligible]) > 1.00000001).any():
            raise ValueError("Expected finite own-factor ranks in [-1,1]")
        a = np.where(eligible, np.clip(a, -1, 1), 0)
        result[factor] = np.where(eligible, transform(a, model.choices[factor]), 0)
    return result


def fit(history, *, cutoff, factors, directions, params, output=None, seed=7):
    """Select a fixed map by exact historical after-cost compound return.

    Full valuation dates must be settled strictly before cutoff. Each account
    trades continuously over the fixed last 504 available training dates.
    """
    factors = _validate(factors, directions)
    if set(params) - {"family"}:
        raise ValueError("Only the frozen family parameter is supported")
    family = params.get("family", "dual")
    if family not in FAMILIES:
        raise ValueError("Unknown fixed family")
    cutoff = pd.Timestamp(cutoff)
    if history.observations.empty or history.outcomes.empty or history.execution.empty:
        raise ValueError("Nonempty prior ResearchData required")
    if not ((history.observations.date < cutoff).all()
            and (history.execution.date < cutoff).all()
            and (history.outcomes.date < cutoff).all()
            and (history.outcomes.label_end < cutoff).all()):
        raise ValueError("Fit received nonprior or unsettled data")
    if history.market != "nasdaq100" or history.observations.date.min() < pd.Timestamp("2019-01-01") or history.observations.date.max() >= pd.Timestamp("2024-01-01"):
        raise ValueError("Development boundary is Nasdaq100 2019-2023")
    supplied = history.provenance.get("execution_settings")
    if supplied is None:
        raise ValueError("Common execution settings required")
    settings = supplied if isinstance(supplied, ExecutionSettings) else ExecutionSettings(**supplied)
    dates = sorted(history.execution.date.unique())[-LOOKBACK_DATES:]
    execution = history.execution[history.execution.date.isin(dates)].copy()
    observations = history.observations[history.observations.date.isin(dates)].copy()
    candidate_returns = {f: {name: 0.0 for name in MAPS} for f in factors}
    initial = ExactPayoffModel({f: "identity" for f in factors}, candidate_returns,
        {f: directions[f] for f in factors}, family, str(cutoff), {}, asdict(settings), int(seed))
    # One immutable market evaluation per fixed shape; batching retains separate
    # holdings, costs, cash and trading locks for all 41 factors.
    candidate_signals = {}
    for name in MAPS:
        candidate_signals[name] = predict(replace(initial, choices={f: name for f in factors}),
            observations, factors=factors, directions=directions)
    evaluation = evaluate_signals(execution, candidate_signals, settings,
        prediction_diagnostics=False, include_signal_accounts=True)
    for row in evaluation.signal_performance.itertuples():
        candidate_returns[row.signal][row.method] = float(row.net_total_return)
    causal = {"cutoff": str(cutoff), "max_observation_date": str(history.observations.date.max()),
        "max_execution_date": str(history.execution.date.max()),
        "max_label_end": str(history.outcomes.label_end.max()),
        "selection_start": str(pd.Timestamp(dates[0])), "selection_end": str(pd.Timestamp(dates[-1])),
        "selection_dates": len(dates), "strict_prior_and_settled": True,
        "prediction_inputs": "own contemporaneous oriented factor A only",
        "selection_objective": "common exact after-cost net compound return",
        "map_family": MAPS, "fixed_lookback_dates": LOOKBACK_DATES}
    model = model_for_family(replace(initial, causal=causal), family)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "model.json").write_text(json.dumps(asdict(model), indent=2))
        with (output / "model.pkl").open("wb") as stream:
            pickle.dump(model, stream)
    return model
