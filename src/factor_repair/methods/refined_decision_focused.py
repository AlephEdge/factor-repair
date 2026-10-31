"""Bounded own-factor trading filters selected by actual after-cost decisions.

The finite search and single holdout gate are deliberately small.  No return
forecast, cross-factor replacement signal, or prediction-time label is used.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

KEYS = ["date", "asset"]
HALF_LIVES = (1, 3, 10)
WEIGHTS = (0.25, 0.50)
CANDIDATES = ((0.0, 1),) + tuple((w, h) for h in HALF_LIVES for w in WEIGHTS)
MEMORY_MULTIPLIER = 4
MAX_HISTORY = MEMORY_MULTIPLIER * max(HALF_LIVES)
MAX_MEMORY_DIFFERENCE = 0.5
BLOCK_SE_PENALTY = 1.0


def _contract(factors, directions, model=None):
    factors = list(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError("Supply unique factor names")
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError("Supply an explicit +1/-1 direction for every factor")
    if model is not None and (
        factors != list(model["factors"])
        or any(directions[f] != model["directions"][f] for f in factors)
    ):
        raise ValueError("Prediction factors and directions must match the fitted contract")
    return factors


def _observations(table, factors):
    columns = KEYS + ["eligible"] + list(factors)
    if not table.columns.is_unique or not set(columns) <= set(table):
        raise ValueError("Observations require date, asset, eligible, and every factor")
    result = table[columns].copy()
    result["date"] = pd.to_datetime(result.date, errors="raise")
    if result[KEYS].isna().any().any() or result.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate observation keys")
    if not result.asset.map(lambda value: isinstance(value, str)).all():
        raise ValueError("Asset identifiers must be strings")
    if not result.eligible.isin([True, False, 0, 1]).all():
        raise ValueError("Invalid eligibility indicator")
    result["eligible"] = result.eligible.astype(bool)
    eligible = result.eligible.to_numpy()
    for factor in factors:
        if not np.isfinite(result[factor].to_numpy(float)[eligible]).all():
            raise ValueError("Eligible factor observations must be finite")
    # Inactive valuation placeholders do not enter the filter's state.
    result.loc[~result.eligible, factors] = 0.0
    return result


def _past_history(observations, factors, histories):
    """History is observation-only and strictly earlier than this prediction batch."""
    if observations.empty:
        return observations.copy()
    earliest = observations.date.min()
    pieces = []
    for history in histories:
        if history is not None and hasattr(history, "observations"):
            history = history.observations
        if history is None or history.empty:
            continue
        # Filter before inspecting values, including any outcome columns a caller
        # accidentally retained.  Future/overlapping history cannot change output.
        dates = pd.to_datetime(history.date, errors="raise")
        prior_dates = sorted(dates[dates < earliest].unique())[-MAX_HISTORY:]
        past = history.loc[dates.isin(prior_dates)]
        if not past.empty:
            pieces.append(_observations(past, factors))
    if not pieces:
        return observations.iloc[:0].copy()
    past = pd.concat(pieces, ignore_index=True).drop_duplicates(KEYS, keep="last")
    dates = sorted(past.date.unique())[-MAX_HISTORY:]
    return past[past.date.isin(dates)].sort_values(KEYS).reset_index(drop=True)


def _filtered(observations, factors, directions, weight, half_life, history=None, *, _prepared=False):
    """Causal, finite exponentially weighted history of the *original* factor.

    For each eligible run, m_t is the normalized weighted mean of the previous
    4h eligible sessions, with weights 2**(-(lag-1)/h).  The signal is
    z_t + w*clip(m_t-z_t, -.5, .5).  The direct derivative in z_t is at least
    1-w >= .5, and the absolute adjustment is at most .25 rank units.
    """
    current = observations if _prepared else _observations(observations, factors)
    orientation = np.array([directions[f] for f in factors])
    result = current[KEYS].reset_index(drop=True)
    if current.empty or weight == 0:
        # Column-wise orientation avoids a whole-panel temporary float cube.
        for factor in factors:
            result[factor] = current[factor].to_numpy(float) * directions[factor]
        return result
    if (weight, half_life) not in CANDIDATES:
        raise ValueError("Filter parameters must belong to the frozen candidate set")
    past = _past_history(current, factors, [history])
    assets = pd.Index(sorted(set(current.asset) | set(past.asset)))
    shape = (len(assets), len(factors))
    decay = 2.0 ** (-1.0 / half_life)
    length = MEMORY_MULTIPLIER * half_life
    numerator = np.zeros(shape, dtype=float)
    denominator = np.zeros(shape[0], dtype=float)
    run = np.zeros(shape[0], dtype=int)
    ring = np.zeros((length, *shape), dtype=float)
    # Only the output scales with panel length.  Working state is O(40*A*F),
    # avoiding a second whole-panel tensor for larger transfer universes.
    values = np.empty((len(current), len(factors)), dtype=np.float32)
    tick = 0
    for frame, emit in ((past, False), (current, True)):
        order = np.argsort(frame.date.to_numpy(), kind="stable")
        ordered_dates = frame.date.to_numpy()[order]
        boundaries = np.r_[0, np.flatnonzero(ordered_dates[1:] != ordered_dates[:-1]) + 1, len(order)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if start == end:
                continue
            positions = order[start:end]
            day = frame.iloc[positions]
            ai = assets.get_indexer(day.asset)
            active = np.zeros(shape[0], dtype=bool)
            active[ai] = day.eligible.to_numpy(bool)
            z = np.zeros(shape, dtype=float)
            z[ai] = day[factors].to_numpy(float) * orientation
            score = z.copy()
            has_memory = (denominator > 0) & active
            if has_memory.any():
                memory = numerator[has_memory] / denominator[has_memory, None]
                difference = np.clip(memory - z[has_memory],
                                     -MAX_MEMORY_DIFFERENCE, MAX_MEMORY_DIFFERENCE)
                score[has_memory] += weight * difference
            if emit:
                values[positions] = score[ai]
            run = np.where(active, run + 1, 0)
            numerator = z + decay * numerator
            denominator = 1.0 + decay * denominator
            expired = run > length
            if expired.any():
                numerator[expired] -= decay ** length * ring[tick % length, expired]
                denominator[expired] -= decay ** length
            numerator[~active] = 0.0
            denominator[~active] = 0.0
            ring[tick % length] = z
            tick += 1
    result[factors] = values
    return result


def _settled_execution(data, cutoff):
    """Use full valuation rows only for dates whose labels ended before cutoff.

    Only label timestamps are accessed.  Targets and label validity never drive
    either stock eligibility or this decision-focused objective.
    """
    ends = data.outcomes[KEYS + ["label_end"]].copy()
    ends["date"] = pd.to_datetime(ends.date)
    ends["label_end"] = pd.to_datetime(ends.label_end)
    settled = (ends.label_end < pd.Timestamp(cutoff)).groupby(ends.date).all().sort_index()
    if (settled & (~settled).cummax()).any():
        raise ValueError("Settlement cannot remove interior valuation dates")
    dates = settled[settled].index
    frame = data.execution[data.execution.date.isin(dates)].copy()
    if frame.empty:
        raise ValueError("No execution dates settled strictly before the fit cutoff")
    return frame


def _execute(frame, signals, settings):
    table = signals[signals.date.isin(frame.date.unique())]
    evaluation = evaluate_signals(frame, {"candidate": table}, settings,
                                  prediction_diagnostics=False)
    return evaluation.daily.set_index("date").sort_index(), evaluation.performance.iloc[0].to_dict()


def _comparison(candidate, baseline, periods_per_year):
    candidate, baseline = candidate.align(baseline, join="inner", axis=0)
    if candidate.empty or not np.isfinite(candidate.net_return).all():
        raise ValueError("Execution produced no finite aligned returns")
    paired = np.log1p(candidate.net_return) - np.log1p(baseline.net_return)
    quarterly = paired.groupby(paired.index.to_period("Q")).mean() * periods_per_year
    block_se = float(quarterly.std(ddof=1) / np.sqrt(len(quarterly))) if len(quarterly) > 1 else float("inf")
    gain = float(paired.mean() * periods_per_year)
    return dict(
        annualized_net_log_gain=gain,
        quarter_block_se=block_se,
        robust_gain=gain - BLOCK_SE_PENALTY * block_se,
        cost_change=float(candidate.cost.mean() - baseline.cost.mean()),
        turnover_change=float(candidate.turnover.mean() - baseline.turnover.mean()),
        positive_quarters=int((quarterly > 0).sum()), quarters=len(quarterly),
        worst_quarter_gain=float(quarterly.min()),
    )


def fit(train, validation, *, factors, directions, output, seed=7):
    """Seven training simulations, then baseline and one candidate on validation.

    Quarter-block SE is an instability regularizer, not a calibrated confidence
    interval.  Validation is a single accept/reject check with no runner-up retry.
    """
    factors = _contract(factors, directions)
    train_observations = _observations(train.observations, factors)
    valid_observations = _observations(validation.observations, factors)
    if train_observations.empty or valid_observations.empty:
        raise ValueError("Training and validation observations cannot be empty")
    if train_observations.date.max() >= valid_observations.date.min():
        raise ValueError("Training must precede validation")
    settings = ExecutionSettings(**train.provenance["execution_settings"])
    train_cutoff = valid_observations.date.min()
    validation_cutoff = valid_observations.date.max().normalize() + pd.Timedelta(days=1)
    train_execution = _settled_execution(train, train_cutoff)
    valid_execution = _settled_execution(validation, validation_cutoff)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # Persist the budget before observing candidate objective values.
    protocol = dict(
        candidates=[dict(candidate=i, weight=w, half_life=h) for i, (w, h) in enumerate(CANDIDATES)],
        max_train_simulations=len(CANDIDATES), max_validation_simulations=2,
        objective="paired annualized daily net-log gain minus one SE of quarter-block gains",
        train_screen="robust gain > 0 and mean paid cost no higher than identity",
        validation_gate="one train winner only: net-log gain > 0, at least half quarters positive, paid cost no higher",
        expression="z + weight * clip(finite_prior_EWMA(z)-z, -0.5, 0.5)",
        inputs="same original factor and its prior eligible history; fixed directions; eligibility resets memory",
        memory="previous 4*half_life consecutive eligible sessions; first eligible session is identity",
        train_cutoff_exclusive=str(train_cutoff), validation_cutoff_exclusive=str(validation_cutoff),
        execution=settings.__dict__, seed=int(seed),
    )
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows = []
    baseline, train_base_metrics = _execute(
        train_execution, _filtered(train_observations, factors, directions, 0.0, 1, _prepared=True), settings)
    rows.append(dict(candidate=0, weight=0.0, half_life=1,
                     **{f"train_{k}": v for k, v in _comparison(baseline, baseline, settings.periods_per_year).items()}))
    for i, (weight, half_life) in enumerate(CANDIDATES[1:], start=1):
        signals = _filtered(train_observations, factors, directions, weight, half_life, _prepared=True)
        daily, _ = _execute(train_execution, signals, settings)
        row = dict(candidate=i, weight=weight, half_life=half_life,
                   **{f"train_{k}": v for k, v in _comparison(daily, baseline, settings.periods_per_year).items()})
        rows.append(row)
        print(f"refined_decision_focused train {i + 1}/{len(CANDIDATES)}: "
              f"robust gain {row['train_robust_gain']:.6f}; {time.monotonic() - started:.1f}s", flush=True)
    admissible = [r for r in rows[1:] if r["train_robust_gain"] > 0 and r["train_cost_change"] <= 1e-12]
    winner = max(admissible, key=lambda r: (r["train_robust_gain"], -r["candidate"]))["candidate"] if admissible else 0
    valid_baseline, valid_base_metrics = _execute(
        valid_execution, _filtered(valid_observations, factors, directions, 0.0, 1, _prepared=True), settings)
    selected = 0
    validation_metrics = valid_base_metrics
    if winner:
        weight, half_life = CANDIDATES[winner]
        past = _past_history(valid_observations, factors, [train_observations])
        signals = _filtered(valid_observations, factors, directions, weight, half_life, past, _prepared=True)
        daily, candidate_metrics = _execute(valid_execution, signals, settings)
        check = _comparison(daily, valid_baseline, settings.periods_per_year)
        rows[winner].update({f"validation_{k}": v for k, v in check.items()})
        if (check["annualized_net_log_gain"] > 0 and check["cost_change"] <= 1e-12
                and check["positive_quarters"] >= math.ceil(check["quarters"] / 2)):
            selected = winner
            validation_metrics = candidate_metrics
    tail_dates = sorted(valid_observations.date.unique())[-MAX_HISTORY:]
    warm_history = valid_observations[valid_observations.date.isin(tail_dates)]
    if len(tail_dates) < MAX_HISTORY:
        warm_history = pd.concat([
                train_observations[train_observations.date.isin(
                    sorted(train_observations.date.unique())[-(MAX_HISTORY-len(tail_dates)):])],
                warm_history], ignore_index=True)
    model = dict(
        version=1, weight=CANDIDATES[selected][0], half_life=CANDIDATES[selected][1],
        train_winner=int(winner), selected=int(selected), factors=list(factors),
        directions={f: int(directions[f]) for f in factors}, seed=int(seed),
        warm_history=warm_history.reset_index(drop=True),
    )
    pd.DataFrame(rows).to_csv(output / "search.csv", index=False)
    report = dict(protocol, train_winner=int(winner), selected=int(selected),
                  accepted=bool(selected), train_baseline=train_base_metrics,
                  validation_baseline=valid_base_metrics, validation_selected=validation_metrics,
                  seconds=time.monotonic() - started)
    (output / "settings.json").write_text(json.dumps(report, indent=2) + "\n")
    return model


def predict(model, observations, *, factors, directions, history=None):
    factors = _contract(factors, directions, model)
    current = _observations(observations, factors)
    past = _past_history(current, factors, [model.get("warm_history"), history])
    return _filtered(current, factors, directions, model["weight"], model["half_life"], past, _prepared=True)
