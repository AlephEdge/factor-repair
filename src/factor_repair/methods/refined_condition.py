"""One transparent reliability condition per original factor.

The model can only multiply each oriented original factor by a positive,
bounded function of one contemporaneously observed auxiliary rank. It cannot
combine factors, reverse their directions, or learn from prediction history.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..signal_evaluation import ExecutionSettings, evaluate_signals

KEYS = ["date", "asset"]
STRENGTHS = (0.0, 0.25, 0.5)
TRAIN_STRENGTH = 0.5
MIN_DATES = 126
MIN_STOCKS = 20


@dataclass(frozen=True)
class ConditionRule:
    factor: str
    feature: str
    side: int
    mean_ic_gain: float
    standard_error: float
    positive_years: int
    years: int


@dataclass
class ConditionModel:
    factors: tuple[str, ...]
    directions: dict[str, int]
    rules: tuple[ConditionRule, ...]
    strength: float
    available_from: pd.Timestamp
    training_cutoff: pd.Timestamp
    diagnostics: dict


def _check_inputs(observations, factors, directions):
    factors = list(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError("Supply distinct factor names")
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError("Supply an explicit +1/-1 direction for every factor")
    if not observations.columns.is_unique or not set(KEYS + factors) <= set(observations):
        raise ValueError("Observations require unique columns, date/asset and every factor")
    if observations[KEYS].isna().any().any() or observations.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate observation keys")
    if not np.isfinite(observations[factors].to_numpy(float)).all():
        raise ValueError("Original factor observations must be finite")
    dates = pd.to_datetime(observations.date, errors="raise")
    if "feature_date" in observations and not (pd.to_datetime(observations.feature_date) < dates).all():
        raise ValueError("Every feature must be available strictly before its decision")
    return factors


def _state_ranks(observations, feature):
    """Current eligible cross-sectional percentile, centered in [-1, 1].

    Missing state, inactive rows, a constant state, or a one-stock section
    receive zero (the identity multiplier), never a label-derived substitute.
    """
    values = pd.to_numeric(observations[feature], errors="coerce")
    eligible = observations.eligible.astype(bool) if "eligible" in observations else pd.Series(True, index=observations.index)
    values = values.where(eligible & np.isfinite(values))
    work = pd.DataFrame({"date": pd.to_datetime(observations.date).to_numpy(), "value": values.to_numpy()})
    grouped = work.groupby("date", sort=False).value
    ranks = grouped.rank(method="average")
    counts = grouped.transform("count")
    state = (2 * (ranks - 1) / (counts - 1) - 1).where(counts > 1, 0.0)
    return state.fillna(0.0).to_numpy(float)


def _apply(observations, factors, directions, rules, strength):
    result = observations[KEYS].copy()
    values = observations[factors].to_numpy(float) * np.array([directions[f] for f in factors])
    positions = {factor: i for i, factor in enumerate(factors)}
    states = {}
    for rule in rules:
        if rule.factor not in positions:
            continue
        if rule.feature not in observations:
            raise ValueError(f"Selected condition needs observed feature: {rule.feature}")
        if rule.feature not in states:
            states[rule.feature] = _state_ranks(observations, rule.feature)
        values[:, positions[rule.factor]] *= 1.0 + strength * rule.side * states[rule.feature]
    result[factors] = values
    return result


def _daily_correlations(frame, values):
    """Date-balanced Spearman IC on already settled, eligible labels only."""
    if values.ndim == 1:
        values = values[:, None]
    dates, rows = [], []
    for date, indices in frame.groupby("date", sort=True).indices.items():
        indices = np.asarray(indices)
        if len(indices) < MIN_STOCKS:
            continue
        target = rankdata(frame.target.to_numpy(float)[indices])
        target -= target.mean()
        ranked = rankdata(values[indices], axis=0)
        ranked -= ranked.mean(axis=0)
        denom = np.sqrt((target * target).sum() * (ranked * ranked).sum(axis=0))
        corr = np.divide(target @ ranked, denom, out=np.zeros(values.shape[1]), where=denom > 0)
        dates.append(date)
        rows.append(corr)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates), columns=range(values.shape[1]))


def _learn_rules(train, factors, directions, cutoff):
    # Rank state on the *full observed cross-section*. Label validity must not
    # change which stocks define a current state percentile.
    observed = train.observations.reset_index(drop=True)
    settled = train.supervised(cutoff).copy()
    if settled.empty:
        return (), [], []
    key_index = pd.MultiIndex.from_frame(observed[KEYS])
    settled_index = pd.MultiIndex.from_frame(settled[KEYS])
    locations = key_index.get_indexer(settled_index)
    if (locations < 0).any():
        raise ValueError("Supervised rows fall outside observations")
    base = settled[factors].to_numpy(float) * np.array([directions[f] for f in factors])
    baseline = _daily_correlations(settled, base)
    if len(baseline) < MIN_DATES:
        return (), [], []
    candidates, records, usable = [], [], []
    for feature in sorted(train.features):
        if feature not in observed or feature in factors:
            continue
        state = _state_ranks(observed, feature)[locations]
        # A date-constant condition cannot alter a positive-scaled ranking.
        cross_std = pd.Series(state).groupby(settled.date.to_numpy()).std()
        if cross_std.fillna(0).gt(0.05).mean() < 0.5:
            continue
        usable.append(feature)
        for side in (-1, 1):
            scores = base * (1.0 + TRAIN_STRENGTH * side * state[:, None])
            gains = _daily_correlations(settled, scores) - baseline
            for j, factor in enumerate(factors):
                gain = gains[j]
                mean = float(gain.mean())
                # Calendar-quarter means allow serial dependence within a
                # quarter instead of pretending daily ICs are independent.
                blocks = gain.groupby(gain.index.to_period("Q")).mean()
                se = float(blocks.std(ddof=1) / np.sqrt(len(blocks))) if len(blocks) > 1 else float("inf")
                yearly = gain.groupby(gain.index.year).mean()
                positive = int((yearly > 0).sum())
                accepted = mean > max(0.0005, se) and positive >= int(np.ceil(0.6 * len(yearly)))
                rule = ConditionRule(factor, feature, side, mean, se, positive, len(yearly))
                records.append(dict(**asdict(rule), accepted=bool(accepted), objective=float(mean - se)))
                if accepted:
                    candidates.append(rule)
    rules = []
    for factor in factors:
        options = [rule for rule in candidates if rule.factor == factor]
        if options:
            # Sort order is explicit so seed and input row order do not affect
            # ties. Exactly one auxiliary condition can change each factor.
            options.sort(key=lambda rule: (-(rule.mean_ic_gain - rule.standard_error), rule.feature, rule.side))
            rules.append(options[0])
    return tuple(rules), records, usable


def _settings(train, validation):
    values = validation.provenance.get("execution_settings", train.provenance.get("execution_settings"))
    if values is None:
        raise ValueError("Supply common execution_settings in ResearchData.provenance")
    return values if isinstance(values, ExecutionSettings) else ExecutionSettings(**values)


def fit(train, validation, *, factors, directions, output=None, seed=7):
    """Fit training rules and select one global strength on validation.

    Only labels with label_end strictly before the relevant cutoff are read.
    Final rules become usable after the last validation observation. The
    public predictor returns identity for earlier dates, so a fitted model
    cannot retroactively exploit its selection labels.
    """
    factors = _check_inputs(train.observations, factors, directions)
    _check_inputs(validation.observations, factors, directions)
    if train.observations.empty or validation.observations.empty:
        raise ValueError("Training and validation observations must be nonempty")
    if pd.Timestamp(train.observations.date.max()) >= pd.Timestamp(validation.observations.date.min()):
        raise ValueError("Training must strictly precede validation")
    training_cutoff = pd.Timestamp(validation.observations.date.min())
    available_from = pd.Timestamp(validation.observations.date.max()).normalize() + pd.Timedelta(days=1)
    rules, records, features = _learn_rules(train, factors, directions, training_cutoff)
    common_settings = _settings(train, validation)
    strengths = STRENGTHS if rules else (0.0,)
    signals = {str(strength): _apply(validation.observations, factors, directions, rules, strength)
               for strength in strengths}
    measured = evaluate_signals(validation.execution, signals, common_settings,
        outcomes=validation.outcomes, settled_through=available_from - pd.Timedelta(nanoseconds=1))
    # The identity is first and wins exact ties. No validation-specific factor
    # rules, thresholds, covariates or direction changes are learned.
    table = measured.performance.set_index("method")
    objective = "net_excess_total_return"
    if objective not in table:
        raise ValueError(f"Common evaluator must supply {objective}")
    strength = max(strengths, key=lambda value: float(table.loc[str(value), objective]))
    diagnostics = dict(seed=int(seed), training_cutoff=str(training_cutoff), available_from=str(available_from),
        usable_features=features, candidate_count=len(records), accepted_factors=len(rules),
        chosen_strength=float(strength), objective=objective,
        validation_selection=measured.performance.to_dict("records"),
        validation_rank_ic=measured.prediction.to_dict("records"), candidates=records,
        timing="train labels settled before validation start; validation labels settled before available_from; prediction history ignored")
    model = ConditionModel(tuple(factors), {f: int(directions[f]) for f in factors}, rules,
        float(strength), available_from, training_cutoff, diagnostics)
    if output is not None:
        destination = Path(output)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "condition_model.pkl").write_bytes(pickle.dumps(model))
        (destination / "condition_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False))
    return model


def predict(model, observations, *, factors, directions, history=None):
    """Return every supplied original factor, keyed and in input row order.

    ``history`` is intentionally ignored: this frozen rule never reads labels,
    execution outcomes, or future observations during prediction.
    """
    factors = _check_inputs(observations, factors, directions)
    for factor in factors:
        if factor not in model.factors or directions[factor] != model.directions[factor]:
            raise ValueError("Prediction factors/directions must match the fitted model")
    result = _apply(observations, factors, directions, (), 0.0)
    active = pd.to_datetime(observations.date) >= model.available_from
    if active.any() and model.strength:
        repaired = _apply(observations.loc[active], factors, directions, model.rules, model.strength)
        result.loc[active, factors] = repaired[factors].to_numpy()
    return result
