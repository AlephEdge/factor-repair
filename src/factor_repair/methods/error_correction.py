"""Repair each factor through probabilities of its pairwise ranking errors.

An error label is exactly a re-encoding of the next-day pair outcome, not an
additional information source.  One shallow classifier is fitted per factor;
its inputs contain that factor and the observed liquidity/volatility/regime
context only.  The original direction is supplied by the frozen common study.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


CONTEXT = ("liquidity", "volatility", "regime")
FEATURES = (
    "factor_gap", "factor_midpoint", "liquidity_high", "liquidity_low",
    "volatility_high", "volatility_low", "regime_pair_mean",
)
PARAMETERS = {
    "pairs_per_date": 64,
    "anchors": 8,
    "prediction_pairs_per_chunk": 131072,
    "max_threads": 2,
    "classifier": {
        "learning_rate": 0.08, "max_iter": 32, "max_leaf_nodes": 7,
        "max_depth": 3, "min_samples_leaf": 40, "l2_regularization": 1.0,
        "max_bins": 63, "early_stopping": False,
    },
    "calibration": "validation intercept-only logit shift; no model selection",
    "tie_policy": "omit factor/return ties in fitting; factor ties predict 0.5 wins",
    "fallback": "constant Jeffreys-smoothed training error rate; 0.5 if no pairs",
}


def _check_factors(observations, factors, directions):
    names = list(factors)
    if not names or len(set(names)) != len(names):
        raise ValueError("Supply nonempty, unique factors")
    missing = set(["date", "asset", "eligible", *CONTEXT, *names]) - set(observations)
    if missing:
        raise ValueError(f"Missing observed columns: {sorted(missing)}")
    if any(directions.get(name) not in (-1, 1) for name in names):
        raise ValueError("Supply an explicit +1/-1 direction for every factor")
    if observations[["date", "asset"]].isna().any().any():
        raise ValueError("Observation keys cannot be missing")
    if observations.duplicated(["date", "asset"]).any():
        raise ValueError("Duplicate date/asset observations")
    return names


def _date_range(frame, column="date"):
    if frame.empty:
        return {"start": None, "end": None}
    return {"start": str(pd.Timestamp(frame[column].min()).date()),
            "end": str(pd.Timestamp(frame[column].max()).date())}


def _settled(data, names):
    """Keep labels whose full interval is inside the supplied observation split."""
    observations = data.observations
    columns = ["date", "asset", "eligible", *names, *CONTEXT]
    table = observations[columns].merge(
        data.outcomes[["date", "asset", "target", "label_end", "label_valid"]],
        on=["date", "asset"], validate="one_to_one")
    if observations.empty:
        return table
    first, last = observations.date.min(), observations.date.max()
    mask = table.eligible.astype(bool) & table.label_valid.astype(bool)
    mask &= (table.label_end >= first) & (table.label_end <= last)
    mask &= table.label_end > table.date
    mask &= np.isfinite(table[["target", *CONTEXT]].to_numpy(dtype=float)).all(axis=1)
    return table.loc[mask].sort_values(["date", "asset"]).reset_index(drop=True)


def _sample_pairs(table, seed, budget):
    """Sample unordered stock pairs before inspecting any factor or pair outcome."""
    rng = np.random.default_rng(seed)
    left, right = [], []
    for positions in table.groupby("date", sort=True).indices.values():
        positions = np.asarray(positions, dtype=np.int64)
        n = len(positions)
        possible = n * (n - 1) // 2
        if possible == 0:
            continue
        if possible <= budget:
            a, b = np.triu_indices(n, 1)
        else:
            # Rejection sampling avoids an O(N**2) pair table for large universes.
            chosen = set()
            while len(chosen) < budget:
                draws = rng.integers(0, n, size=(2 * budget, 2))
                for x, y in draws:
                    if x != y:
                        chosen.add((min(int(x), int(y)), max(int(x), int(y))))
                    if len(chosen) == budget:
                        break
            pair_array = np.asarray(sorted(chosen), dtype=np.int64)
            a, b = pair_array[:, 0], pair_array[:, 1]
        left.append(positions[a])
        right.append(positions[b])
    if not left:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(left), np.concatenate(right)


def _features(values, context, high, low):
    """The high/low stock is defined by this factor's frozen native direction."""
    return np.column_stack((
        values[high] - values[low], (values[high] + values[low]) / 2,
        context[high, 0], context[low, 0], context[high, 1], context[low, 1],
        (context[high, 2] + context[low, 2]) / 2,
    )).astype(np.float32)


def _training_pairs(table, factor, direction, pair_indices):
    left, right = pair_indices
    values = table[factor].to_numpy(dtype=float) * direction
    target = table.target.to_numpy(dtype=float)
    context = table[list(CONTEXT)].to_numpy(dtype=float)
    finite = np.isfinite(values[left]) & np.isfinite(values[right])
    tied_factor = values[left] == values[right]
    tied_target = target[left] == target[right]
    keep = finite & ~tied_factor & ~tied_target
    left, right = left[keep], right[keep]
    high = np.where(values[left] > values[right], left, right)
    low = np.where(values[left] > values[right], right, left)
    error = (target[high] < target[low]).astype(np.int8)
    return _features(values, context, high, low), error, {
        "sampled_pairs": int(len(keep)), "used_pairs": int(keep.sum()),
        "factor_ties": int(tied_factor.sum()), "return_ties": int(tied_target.sum()),
        "nonfinite_factor_pairs": int((~finite).sum()),
        "errors": int(error.sum()), "correct": int(len(error) - error.sum()),
    }


def _sigmoid(x):
    # Clipping is enough here because probabilities are clipped before logits.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _raw_probability(state, features):
    if state["classifier"] is None:
        return np.full(len(features), state["constant_error_probability"], dtype=float)
    return state["classifier"].predict_proba(features)[:, 1]


def _calibrate(state, features, labels):
    calibration = {"method": "intercept_only_logit_shift", "logit_shift": 0.0,
                   "pairs": int(len(labels)), "status": "identity"}
    if state["classifier"] is None:
        calibration["status"] = "identity_constant_training_fallback"
        return calibration
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        calibration["status"] = "identity_insufficient_validation_classes"
        return calibration
    raw = _raw_probability(state, features)
    logits = _logit(raw)
    # Only the validation error base rate adjusts the intercept.  The tree
    # count, tree shape, factor direction and probability slope remain fixed.
    target_rate = (labels.sum() + 0.5) / (len(labels) + 1.0)
    lower, upper = -20.0, 20.0
    for _ in range(50):
        midpoint = (lower + upper) / 2
        if _sigmoid(logits + midpoint).mean() < target_rate:
            lower = midpoint
        else:
            upper = midpoint
    shift = (lower + upper) / 2
    calibrated = _sigmoid(logits + shift)
    calibration.update(status="fitted", logit_shift=float(shift),
                       observed_error_rate=float(labels.mean()),
                       raw_mean_probability=float(raw.mean()),
                       calibrated_mean_probability=float(calibrated.mean()),
                       brier_before=float(np.mean((raw - labels) ** 2)),
                       brier_after=float(np.mean((calibrated - labels) ** 2)))
    return calibration


def fit(train, validation, *, factors, directions, output, seed=7):
    """Fit frozen independent classifiers and save model, metadata and JSONL log.

    Validation is used solely to calibrate one probability intercept per fitted
    classifier.  It does not select hyperparameters, stopping rounds or factors.
    Labels ending after each input split's last observation date are excluded.
    """
    names = _check_factors(train.observations, factors, directions)
    _check_factors(validation.observations, names, directions)
    if (not train.observations.empty and not validation.observations.empty
            and train.observations.date.max() >= validation.observations.date.min()):
        raise ValueError("Training and validation observation intervals overlap")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fitted, heldout = _settled(train, names), _settled(validation, names)
    train_pairs = _sample_pairs(fitted, seed, PARAMETERS["pairs_per_date"])
    validation_pairs = _sample_pairs(heldout, seed + 1, PARAMETERS["pairs_per_date"])
    metadata = {
        "method": "pairwise_error_correction", "seed": int(seed),
        "parameters": PARAMETERS, "factors": names,
        "directions": {name: int(directions[name]) for name in names},
        "feature_names": list(FEATURES),
        "train": {"market": train.market, "observations": len(train.observations),
                  "observation_interval": _date_range(train.observations),
                  "supervised_rows": len(fitted), "supervised_interval": _date_range(fitted),
                  "label_end_interval": _date_range(fitted, "label_end")},
        "validation": {"market": validation.market,
                       "observations": len(validation.observations),
                       "observation_interval": _date_range(validation.observations),
                       "supervised_rows": len(heldout),
                       "supervised_interval": _date_range(heldout),
                       "label_end_interval": _date_range(heldout, "label_end")},
        "scientific_scope": (
            "The error is a re-encoding of a next-day pair comparison, not extra "
            "information. No other factor enters a factor's model. Fixed sampled "
            "pairs limit training cost; eight contemporaneous eligible factor "
            "quantile anchors approximate expected wins. No outcome or history "
            "is read during prediction. Ineligible rows receive score 0.5."),
        "factor_status": {},
    }
    model = {"version": 1, "factors": names, "directions": metadata["directions"],
             "models": {}, "metadata": metadata}
    with (output / "training_log.jsonl").open("w") as log, threadpool_limits(limits=2):
        for ordinal, name in enumerate(names):
            started = time.perf_counter()
            x, y, train_stats = _training_pairs(fitted, name, directions[name], train_pairs)
            vx, vy, validation_stats = _training_pairs(
                heldout, name, directions[name], validation_pairs)
            state = {"classifier": None,
                     "constant_error_probability": float((y.sum() + 0.5) / (len(y) + 1)),
                     "calibration": None}
            if len(y) and len(np.unique(y)) == 2:
                estimator = HistGradientBoostingClassifier(
                    **PARAMETERS["classifier"], random_state=seed + ordinal)
                estimator.fit(x, y)
                state["classifier"] = estimator
                status = "trained"
            else:
                status = "constant_no_pairs" if len(y) == 0 else "constant_single_class"
            state["calibration"] = _calibrate(state, vx, vy)
            model["models"][name] = state
            record = {"factor": name, "status": status, "train": train_stats,
                      "validation": validation_stats,
                      "constant_error_probability": state["constant_error_probability"],
                      "calibration": state["calibration"],
                      "elapsed_seconds": round(time.perf_counter() - started, 6)}
            metadata["factor_status"][name] = record
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(f"[error_correction] {ordinal + 1}/{len(names)} {name}: "
                  f"{status}, train_pairs={len(y)}, validation_pairs={len(vy)}", flush=True)
    joblib.dump(model, output / "model.joblib")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return model


def _score_chunk(state, values, context, queries, anchor_rows):
    n_anchors = PARAMETERS["anchors"]
    left = np.repeat(queries, n_anchors)
    right = np.concatenate(anchor_rows)
    signs = np.sign(values[left] - values[right])
    high = np.where(signs > 0, left, right)
    low = np.where(signs > 0, right, left)
    wins = np.full(len(left), 0.5, dtype=float)
    non_ties = signs != 0
    if non_ties.any():
        features = _features(values, context, high[non_ties], low[non_ties])
        probability = _raw_probability(state, features)
        shift = state["calibration"]["logit_shift"]
        if shift:
            probability = _sigmoid(_logit(probability) + shift)
        wins[non_ties] = np.where(signs[non_ties] > 0, 1 - probability, probability)
    return wins.reshape(-1, n_anchors).mean(axis=1)


def predict(model, observations, *, factors, directions, history=None):
    """Score the supplied factor values using eight same-date quantile anchors.

    This function reads observation columns only.  It recomputes anchors and
    comparisons on every call, including calls with jointly permuted factors.
    All rows are returned; eligibility alone determines the anchor/query set.
    """
    names = _check_factors(observations, factors, directions)
    if any(name not in model["models"] for name in names):
        raise ValueError("Prediction requested a factor absent from the frozen model")
    if any(int(directions[name]) != model["directions"][name] for name in names):
        raise ValueError("Prediction direction differs from the frozen training direction")
    result = observations[["date", "asset"]].copy().reset_index(drop=True)
    active = observations.eligible.to_numpy(dtype=bool)
    context = observations[list(CONTEXT)].to_numpy(dtype=float)
    if not np.isfinite(context[active]).all():
        raise ValueError("Eligible prediction context must be finite")
    day_groups = [np.asarray(indices, dtype=np.int64) for indices in
                  observations.groupby("date", sort=True).indices.values()]
    day_groups = [indices[active[indices]] for indices in day_groups]
    day_groups = [indices for indices in day_groups if len(indices)]
    assets = observations.asset.astype(str).to_numpy()
    anchor_quantiles = (np.arange(PARAMETERS["anchors"]) + 0.5) / PARAMETERS["anchors"]
    with threadpool_limits(limits=2):
        for name in names:
            values = observations[name].to_numpy(dtype=float) * directions[name]
            if not np.isfinite(values[active]).all():
                raise ValueError(f"Eligible factor {name} must be finite")
            scores = np.full(len(observations), 0.5, dtype=float)
            chunks, anchor_chunks, chunk_size = [], [], 0
            for indices in day_groups:
                order = indices[np.lexsort((assets[indices], values[indices]))]
                anchor_positions = np.minimum(
                    (anchor_quantiles * len(order)).astype(int), len(order) - 1)
                anchors = order[anchor_positions]
                chunks.append(indices)
                anchor_chunks.append(np.tile(anchors, len(indices)))
                chunk_size += len(indices) * PARAMETERS["anchors"]
                if chunk_size >= PARAMETERS["prediction_pairs_per_chunk"]:
                    query_rows = np.concatenate(chunks)
                    scores[query_rows] = _score_chunk(
                        model["models"][name], values, context, query_rows, anchor_chunks)
                    chunks, anchor_chunks, chunk_size = [], [], 0
            if chunks:
                query_rows = np.concatenate(chunks)
                scores[query_rows] = _score_chunk(
                    model["models"][name], values, context, query_rows, anchor_chunks)
            result[name] = scores
    return result
