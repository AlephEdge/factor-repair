"""Partially remove factor loadings on observed volatility/liquidity profiles.

The only learned parameter is one global neutralization strength.  Prediction
fits a cross-sectional projection of A, never a return predictor.  In eligible
stock space B = (I - strength * H) A, where H is an orthogonal projection.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

KEYS = ['date', 'asset']
PROFILES = ('volatility', 'liquidity')
STRENGTHS = (0., .25, .5, .75)
MIN_SCORE = .001
TRAIN_START = pd.Timestamp('2019-01-01')
TRAIN_CUTOFF = pd.Timestamp('2023-01-01')


@dataclass(frozen=True)
class ProjectionModel:
    strength: float
    factors: tuple[str, ...]
    directions: dict[str, int]
    selection: tuple[dict, ...]
    seed: int
    mechanism: str = 'partial_cross_sectional_profile_projection_v1'


def _check_request(factors, directions):
    factors = list(factors)
    if not factors or len(factors) != len(set(factors)):
        raise ValueError('Supply distinct original factors')
    if any(directions.get(factor) not in (-1, 1) for factor in factors):
        raise ValueError('Supply an explicit orientation for each factor')
    if set(factors) & set(PROFILES):
        raise ValueError('Original factors cannot be nuisance-profile names')
    return factors


def _transform(observations, factors, directions, strength):
    """Transform each decision cross-section independently; no history is read."""
    if not 0 <= strength <= .75:
        raise ValueError('Strength must preserve at least 25% of each component')
    required = KEYS + ['eligible'] + factors + list(PROFILES)
    if not set(required) <= set(observations):
        raise ValueError(f'Missing prediction inputs: {sorted(set(required)-set(observations))}')
    data = observations[required].copy().reset_index(drop=True)
    data['date'] = pd.to_datetime(data.date, errors='raise')
    if data[KEYS].isna().any().any() or data.duplicated(KEYS).any():
        raise ValueError('Prediction keys must be unique and complete')
    if not data.eligible.isin([0, 1, True, False]).all():
        raise ValueError('Eligibility must be known binary observations')
    eligible = data.eligible.to_numpy(bool)
    values = data[factors].to_numpy(float) * np.array([directions[f] for f in factors])
    profiles = data[list(PROFILES)].to_numpy(float)
    if not np.isfinite(values).all() or not np.isfinite(profiles[eligible]).all():
        raise ValueError('Factor values and eligible profiles must be finite')
    if strength:
        for indices in data.groupby('date', sort=False).indices.values():
            selected = indices[eligible[indices]]
            if len(selected) < 2:
                continue
            x = profiles[selected]
            x = x-x.mean(axis=0, keepdims=True)
            u, singular, _ = np.linalg.svd(x, full_matrices=False)
            if len(singular) == 0 or singular[0] == 0:
                continue
            keep = singular > max(x.shape)*np.finfo(float).eps*singular[0]
            basis = u[:, keep]
            a = values[selected]
            centered = a-a.mean(axis=0, keepdims=True)
            fitted = basis @ (basis.T @ centered)
            values[selected] = a-strength*fitted
    result = data[KEYS].copy()
    result[factors] = values
    return result


def _daily_ic(supervised, scores, factors):
    """Daily Spearman correlations, with ties handled by average ranks."""
    joined = supervised[KEYS+['target']].merge(scores, on=KEYS, validate='one_to_one')
    ranked = joined.groupby('date', sort=False)[['target']+factors].rank(method='average')
    matrix = ranked.to_numpy(float)
    records = []
    for date, indices in joined.groupby('date', sort=True).indices.items():
        if len(indices) < 3:
            continue
        block = matrix[indices]
        centered = block-block.mean(axis=0, keepdims=True)
        target, candidates = centered[:, 0], centered[:, 1:]
        denominator = np.sqrt((target@target)*(candidates*candidates).sum(axis=0))
        correlation = np.divide(target@candidates, denominator,
            out=np.full(len(factors), np.nan), where=denominator > 0)
        records.append({'date': date, **dict(zip(factors, correlation))})
    return pd.DataFrame(records).set_index('date')


def fit(train, validation, *, factors, directions, output, seed):
    """Select one strength on settled 2019--2022 labels; validation is unused.

    Four candidates only.  The score is mean annual paired IC improvement minus
    one standard error across the four annual blocks.  All supplied factors are
    averaged within each date before measuring those blocks.
    """
    factors = _check_request(factors, directions)
    observations = train.observations
    observations = observations.loc[(pd.to_datetime(observations.date) >= TRAIN_START)
        & (pd.to_datetime(observations.date) < TRAIN_CUTOFF)].reset_index(drop=True)
    supervised = train.supervised(TRAIN_CUTOFF, start=TRAIN_START)
    if observations.empty or supervised.empty:
        raise ValueError('Training requires settled 2019--2022 observations')
    years = sorted(pd.to_datetime(supervised.date).dt.year.unique())
    if years != [2019, 2020, 2021, 2022]:
        raise ValueError('The frozen selection protocol requires all four training years')
    baseline = None
    selection = []
    daily_records = []
    for strength in STRENGTHS:
        predictions = _transform(observations, factors, directions, strength)
        ic = _daily_ic(supervised, predictions, factors)
        average = ic.mean(axis=1)
        if baseline is None:
            baseline = average
        paired = (average-baseline).groupby(average.index.year).mean()
        mean_gain = float(paired.mean())
        standard_error = float(paired.std(ddof=1)/np.sqrt(len(paired)))
        score = mean_gain-standard_error
        selection.append(dict(strength=strength, mean_rank_ic=float(average.mean()),
            mean_paired_annual_ic_gain=mean_gain, annual_gain_standard_error=standard_error,
            selection_score=score, **{f'gain_{year}': float(paired[year]) for year in years}))
        daily_records.append(ic.assign(strength=strength).reset_index())
    winner = max(selection, key=lambda row: (row['selection_score'], -row['strength']))
    strength = winner['strength'] if winner['selection_score'] > MIN_SCORE else 0.
    model = ProjectionModel(strength, tuple(factors), {f: int(directions[f]) for f in factors},
        tuple(selection), int(seed))
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selection).to_csv(destination/'training_selection.csv', index=False)
    pd.concat(daily_records, ignore_index=True).to_csv(destination/'training_candidate_ic.csv', index=False)
    (destination/'model.json').write_text(json.dumps(dict(strength=strength, factors=factors,
        directions=model.directions, profiles=PROFILES, seed=int(seed),
        selection_rule='mean annual paired IC gain minus one annual-block standard error > 0.001',
        train_start=str(TRAIN_START.date()), settled_strictly_before=str(TRAIN_CUTOFF.date()),
        validation_used=False, selection=selection), indent=2))
    with (destination/'model.pkl').open('wb') as stream:
        pickle.dump(model, stream)
    return model


def predict(model, observations, *, factors, directions, history=None):
    """Return exactly the supplied observation keys and original factor names.

    History is deliberately ignored: neither future history nor outcomes can
    change this contemporaneous cross-sectional transformation.
    """
    factors = _check_request(factors, directions)
    if not set(factors) <= set(model.factors):
        raise ValueError('Requested factors were not present during fitting')
    if any(directions[f] != model.directions[f] for f in factors):
        raise ValueError('Prediction orientation differs from the fitted model')
    return _transform(observations, factors, directions, model.strength)
