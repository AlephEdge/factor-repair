"""Factor-local ranking-error repair with a coherent residual utility.

For each factor the error probability for its originally higher-ranked stock
is sigmoid(-(u_high-u_low)).  Learning a single utility, rather than an
unrestricted pair classifier, makes comparisons antisymmetric and rankings
transitive.  A ridge prior anchors the utility to the original ordering.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from threadpoolctl import threadpool_limits


CONTEXT = ("volatility",)
FEATURES = ("rank", "rank_squared", "rank_cubed", "rank_x_volatility",
            "rank_squared_x_volatility", "rank_cubed_x_volatility")
PARAMETERS = {
    "pairs_per_date": 128,
    "ridge": 0.02,
    "baseline_strength_bounds": [0.001, 1.0],
    "correction_candidates": [0.0, 0.25, 0.5, 1.0],
    "selection": "one shared correction strength minimizing equal-date, equal-factor validation pair log loss; ties favor less correction",
    "max_optimizer_iterations": 100,
    "max_threads": 2,
    "rank_transform": "eligible same-date midranks scaled to [-1,1]",
    "factor_ties": "share their mean observed volatility rank and therefore the same score",
    "fallback": "original oriented same-date factor rank",
}


def _check(observations, factors, directions):
    names = list(factors)
    if not names or len(names) != len(set(names)):
        raise ValueError("Supply nonempty, unique factors")
    if not observations.columns.is_unique:
        raise ValueError("Observation columns must be unique")
    missing = set(["date", "asset", "eligible", *names, *CONTEXT]) - set(observations)
    if missing:
        raise ValueError(f"Missing observed columns: {sorted(missing)}")
    if any(directions.get(name) not in (-1, 1) for name in names):
        raise ValueError("Supply an explicit +1/-1 direction for every factor")
    if observations[["date", "asset"]].isna().any().any():
        raise ValueError("Observation keys cannot be missing")
    if observations.duplicated(["date", "asset"]).any():
        raise ValueError("Duplicate date/asset observations")
    if not observations.eligible.isin([True, False, 0, 1]).all():
        raise ValueError("Eligibility must be boolean")
    active = observations.eligible.to_numpy(dtype=bool)
    if not np.isfinite(observations.loc[active, [*names, *CONTEXT]].to_numpy(float)).all():
        raise ValueError("Eligible factor and volatility observations must be finite")
    return names


def _ranks(values, groups, active):
    """Only observable eligibility determines the normalization universe."""
    result = np.zeros(len(values), dtype=float)
    for indices in groups:
        indices = indices[active[indices]]
        n = len(indices)
        if n > 1:
            rank = pd.Series(values[indices]).rank(method="average").to_numpy()
            result[indices] = (2.0 * rank - n - 1.0) / (n - 1.0)
    return result


def _observed_design(observations, factor, direction):
    """Features are built before and independently of outcome availability."""
    active = observations.eligible.to_numpy(dtype=bool)
    groups = [np.asarray(x, dtype=np.int64) for x in
              observations.groupby("date", sort=True).indices.values()]
    values = observations[factor].to_numpy(float) * direction
    z = _ranks(values, groups, active)
    volatility = _ranks(observations.volatility.to_numpy(float), groups, active)
    # Tied factors contain no original pair ordering to repair.  Pool their
    # context, so they cannot be separated using a standalone volatility bet.
    for indices in groups:
        indices = indices[active[indices]]
        if len(indices):
            _, inverse = np.unique(values[indices], return_inverse=True)
            sums = np.bincount(inverse, weights=volatility[indices])
            volatility[indices] = sums[inverse] / np.bincount(inverse)[inverse]
    polynomial = np.column_stack((z, z*z, z*z*z))
    design = np.column_stack((polynomial, polynomial * volatility[:, None]))
    return z, design


def _settled(data):
    """Return positional rows and labels settled inside this partition."""
    observations = data.observations
    keyed = observations[["date", "asset", "eligible"]].reset_index(drop=True).copy()
    keyed["_position"] = np.arange(len(keyed))
    table = keyed.merge(data.outcomes[["date", "asset", "target", "label_end", "label_valid"]],
                        on=["date", "asset"], validate="one_to_one")
    if observations.empty:
        return table
    if not table.label_valid.isin([True, False, 0, 1]).all():
        raise ValueError("Outcome validity must be boolean")
    first, last = observations.date.min(), observations.date.max()
    # Filter settlement before reading numeric labels.  In particular a final
    # observation whose next opening lies in the next partition is not fitted.
    mask = table.eligible.astype(bool) & table.label_valid.astype(bool)
    mask &= (table.label_end > table.date) & (table.label_end >= first) & (table.label_end <= last)
    table = table.loc[mask].copy()
    table = table.loc[np.isfinite(table.target.to_numpy(float))]
    return table.sort_values(["date", "asset"]).reset_index(drop=True)


def _sample_pairs(table, seed, budget):
    """Sample before consulting factor values or return comparisons."""
    rng = np.random.default_rng(seed)
    left, right, days = [], [], []
    for day, positions in table.groupby("date", sort=True).indices.items():
        positions = np.asarray(positions, dtype=np.int64)
        n = len(positions)
        possible = n * (n-1) // 2
        if not possible:
            continue
        if possible <= budget:
            a, b = np.triu_indices(n, 1)
        else:
            chosen = set()
            while len(chosen) < budget:
                for a, b in rng.integers(0, n, size=(2*budget, 2)):
                    if a != b:
                        chosen.add((min(int(a), int(b)), max(int(a), int(b))))
                    if len(chosen) == budget:
                        break
            pairs = np.asarray(sorted(chosen), dtype=np.int64)
            a, b = pairs[:, 0], pairs[:, 1]
        left.append(positions[a])
        right.append(positions[b])
        days.extend([day] * len(a))
    if not left:
        return np.empty(0, int), np.empty(0, int), np.empty(0, dtype="datetime64[ns]")
    return np.concatenate(left), np.concatenate(right), np.asarray(days, dtype="datetime64[ns]")


def _pair_design(table, pairs, z, design):
    left, right, days = pairs
    positions = table._position.to_numpy(int)
    returns = table.target.to_numpy(float)
    original_left, original_right = positions[left], positions[right]
    keep = ((z[original_left] != z[original_right]) & (returns[left] != returns[right]))
    left, right, days = left[keep], right[keep], days[keep]
    original_left, original_right = positions[left], positions[right]
    high = np.where(z[original_left] > z[original_right], original_left, original_right)
    low = np.where(z[original_left] > z[original_right], original_right, original_left)
    high_return = np.where(z[original_left] > z[original_right], returns[left], returns[right])
    low_return = np.where(z[original_left] > z[original_right], returns[right], returns[left])
    errors = (high_return < low_return).astype(float)
    if len(days):
        _, inverse, counts = np.unique(days, return_inverse=True, return_counts=True)
        weights = 1.0 / (len(counts) * counts[inverse])
    else:
        weights = np.empty(0)
    return {"gap": z[high]-z[low], "difference": design[high]-design[low],
            "error": errors, "weight": weights, "date": days,
            "sampled": int(len(keep)), "used": int(keep.sum())}


def _loss(logit_win, error):
    return np.logaddexp(0.0, logit_win) - (1.0-error)*logit_win


def _fit_state(pairs):
    gap, differences, error, weight = (pairs[key] for key in
                                     ("gap", "difference", "error", "weight"))
    state = {"baseline_strength": 1.0, "correction": np.zeros(len(FEATURES)),
             "status": "identity_no_pairs", "optimizer_success": True}
    if not len(error):
        return state
    baseline = minimize_scalar(
        lambda b: float(weight @ _loss(b*gap, error)), method="bounded",
        bounds=tuple(PARAMETERS["baseline_strength_bounds"]),
        options={"xatol": 1e-7, "maxiter": 100})
    strength = float(baseline.x)
    offset = strength*gap
    ridge = PARAMETERS["ridge"]

    def objective(theta):
        logits = offset + differences @ theta
        loss = weight @ _loss(logits, error) + 0.5*ridge*(theta @ theta)
        gradient = differences.T @ (weight*(expit(logits)-(1.0-error))) + ridge*theta
        return float(loss), gradient

    fitted = minimize(objective, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B",
                      options={"maxiter": PARAMETERS["max_optimizer_iterations"],
                               "ftol": 1e-12, "gtol": 1e-7, "maxls": 30})
    finite = np.isfinite(fitted.fun) and np.isfinite(fitted.x).all()
    state.update(baseline_strength=strength,
                 correction=fitted.x if finite and fitted.success else np.zeros(len(FEATURES)),
                 status="trained" if finite and fitted.success else "identity_optimizer_failure",
                 optimizer_success=bool(fitted.success), optimizer_iterations=int(fitted.nit),
                 objective=float(fitted.fun) if finite else None,
                 train_baseline_log_loss=float(weight @ _loss(offset, error)))
    return state


def _daily_losses(state, pairs, alpha):
    if not len(pairs["error"]):
        return pd.Series(dtype=float)
    logits = state["baseline_strength"]*pairs["gap"] + alpha*(pairs["difference"] @ state["correction"])
    return pd.Series(_loss(logits, pairs["error"]), index=pairs["date"]).groupby(level=0).mean()


def _interval(frame, column="date"):
    return {"start": None if frame.empty else str(pd.Timestamp(frame[column].min()).date()),
            "end": None if frame.empty else str(pd.Timestamp(frame[column].max()).date())}


def fit(train, validation, *, factors, directions, output, seed=7):
    """Fit error corrections on training labels; select four shared strengths.

    Each date and each factor has equal validation weight.  Validation never
    updates the six correction coefficients.  No execution outcomes are read.
    """
    started = time.perf_counter()
    names = _check(train.observations, factors, directions)
    _check(validation.observations, names, directions)
    if (not train.observations.empty and not validation.observations.empty and
            train.observations.date.max() >= validation.observations.date.min()):
        raise ValueError("Training and validation observation intervals overlap")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fitted, heldout = _settled(train), _settled(validation)
    train_pairs = _sample_pairs(fitted, seed, PARAMETERS["pairs_per_date"])
    valid_pairs = _sample_pairs(heldout, seed+1, PARAMETERS["pairs_per_date"])
    states, diagnostics = {}, {}
    losses = {alpha: [] for alpha in PARAMETERS["correction_candidates"]}
    with threadpool_limits(limits=PARAMETERS["max_threads"]):
        for name in names:
            factor_started = time.perf_counter()
            z, design = _observed_design(train.observations, name, directions[name])
            pairs = _pair_design(fitted, train_pairs, z, design)
            state = _fit_state(pairs)
            vz, vx = _observed_design(validation.observations, name, directions[name])
            vpairs = _pair_design(heldout, valid_pairs, vz, vx)
            for alpha in losses:
                losses[alpha].append(_daily_losses(state, vpairs, alpha).rename(name))
            states[name] = state
            diagnostics[name] = {"status": state["status"],
                "train_sampled_pairs": pairs["sampled"], "train_used_pairs": pairs["used"],
                "validation_sampled_pairs": vpairs["sampled"], "validation_used_pairs": vpairs["used"],
                "baseline_strength": state["baseline_strength"],
                "correction": state["correction"].tolist(),
                "optimizer_success": state["optimizer_success"],
                "train_baseline_log_loss": state.get("train_baseline_log_loss"),
                "train_full_correction_log_loss": float(pairs["weight"] @ _loss(
                    state["baseline_strength"]*pairs["gap"] + pairs["difference"] @ state["correction"],
                    pairs["error"])) if len(pairs["error"]) else None,
                "elapsed_seconds": round(time.perf_counter()-factor_started, 5)}
    candidate_daily = {alpha: pd.concat(series, axis=1).mean(axis=1).dropna()
                       for alpha, series in losses.items()}
    candidate_scores = {alpha: float(series.mean()) for alpha, series in candidate_daily.items()
                        if len(series)}
    selected = min(candidate_scores, key=lambda alpha: (candidate_scores[alpha], alpha)) if candidate_scores else 0.0
    baseline_daily = candidate_daily[0.0]
    selection = []
    for alpha, series in candidate_daily.items():
        difference = (series-baseline_daily).dropna()
        selection.append({"strength": alpha, "mean_validation_pair_log_loss": candidate_scores.get(alpha),
                          "mean_daily_difference_from_identity": float(difference.mean()) if len(difference) else None,
                          "daily_difference_standard_error": float(difference.std(ddof=1)/np.sqrt(len(difference))) if len(difference)>1 else None,
                          "dates": len(series)})
    metadata = {"method": "refined_pairwise_error_correction", "version": 1, "seed": int(seed),
                "parameters": PARAMETERS, "feature_names": list(FEATURES), "required_context": list(CONTEXT),
                "factors": names, "directions": {n: int(directions[n]) for n in names},
                "train": {"market": train.market, "observations": len(train.observations),
                          "observation_interval": _interval(train.observations), "settled_rows": len(fitted),
                          "label_end_interval": _interval(fitted, "label_end")},
                "validation": {"market": validation.market, "observations": len(validation.observations),
                               "observation_interval": _interval(validation.observations), "settled_rows": len(heldout),
                               "label_end_interval": _interval(heldout, "label_end")},
                "selection": selection, "selected_correction_strength": selected,
                "factor_diagnostics": diagnostics, "elapsed_seconds": round(time.perf_counter()-started, 5),
                "scope": "One factor and current observed volatility only; no other factors, asset identifiers, outcomes, execution records or history are prediction inputs. Validation selects one global scalar from four predeclared values."}
    model = {"version": 1, "factors": names, "directions": metadata["directions"],
             "models": states, "correction_strength": selected, "metadata": metadata}
    joblib.dump(model, output/"model.joblib")
    (output/"metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    (output/"training_log.jsonl").write_text("".join(json.dumps({"factor": name, **record}, allow_nan=False)+"\n"
                                                     for name, record in diagnostics.items()))
    return model


def predict(model, observations, *, factors, directions, history=None):
    """Return every supplied row; recompute same-date features without labels.

    History is deliberately unused: future rows cannot change an earlier
    date's scores.  Output utility is ranked on the eligible cross-section;
    inactive rows receive the neutral score 0.5.
    """
    names = _check(observations, factors, directions)
    if any(n not in model["models"] for n in names):
        raise ValueError("Prediction requested a factor absent from the frozen model")
    if any(int(directions[n]) != model["directions"][n] for n in names):
        raise ValueError("Prediction direction differs from the frozen direction")
    result = observations[["date", "asset"]].copy().reset_index(drop=True)
    active = observations.eligible.to_numpy(bool)
    groups = [np.asarray(x, dtype=np.int64) for x in observations.groupby("date", sort=True).indices.values()]
    for name in names:
        z, design = _observed_design(observations, name, directions[name])
        state = model["models"][name]
        utility = state["baseline_strength"]*z + model["correction_strength"]*(design @ state["correction"])
        # This removes arbitrary utility scale while retaining all ties.
        result[name] = 0.5*(_ranks(utility, groups, active)+1.0)
    return result
