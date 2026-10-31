"""Economically selected, factor-anchored linear measurement recovery.

The first fitting objective is exact expected squared error of reconstructing each
observed factor from independently Gaussian-corrupted factor inputs and clean
auxiliary observations.  The same covariance yields every factor's own recovery
head; no head predicts returns.  A bounded displacement preserves the original
measurement, and optional temporal filtering estimates that same factor from
its own past.  The runner selects recovery settings using actual after-cost
portfolio returns rather than reconstruction error. Optional factor-specific
economic gates learn the usefulness of each head's own reconstruction correction
from strictly settled returns; there is no independent return-prediction path.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEYS = ['date', 'asset']
DEFAULT_PARAMS = {'noise_sigma': .1, 'persistence': .35,
                  'max_displacement': .35, 'lookback_years': 3,
                  'max_gap_days': 10, 'auxiliary_ridge': 1e-5,
                  'economic_mode': 'none', 'utility_strength': 5.,
                  'economic_ridge': .001, 'max_gate': 3.}


@dataclass
class ProfitRecoveryModel:
    factors: tuple[str, ...]
    directions: dict[str, int]
    auxiliaries: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coefficient: np.ndarray
    settings: dict[str, Any]
    economic_coefficient: np.ndarray | None = None


def _frame(data):
    frame = data if isinstance(data, pd.DataFrame) else data.observations
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('Expected ResearchData or an observation DataFrame')
    return frame


def _validate(factors, directions):
    factors = tuple(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError('Supply distinct nonempty factor names')
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError('Every factor requires an explicit +1/-1 direction')
    return factors


def _check(frame, columns):
    missing = set(KEYS + list(columns)) - set(frame)
    if missing:
        raise ValueError(f'Missing observations: {sorted(missing)}')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate observation keys')
    if not np.isfinite(frame[list(columns)].to_numpy(float)).all():
        raise ValueError('Nonfinite prediction observations')


def _parameters(params):
    out = dict(DEFAULT_PARAMS)
    if params:
        if set(params) - set(out):
            raise ValueError(f'Unknown recovery parameters: {sorted(set(params)-set(out))}')
        out.update(params)
    if not 0 <= out['noise_sigma'] <= 1:
        raise ValueError('noise_sigma must be in [0, 1]')
    if not 0 <= out['persistence'] < 1:
        raise ValueError('persistence must be in [0, 1)')
    if not 0 <= out['max_displacement'] <= 1:
        raise ValueError('max_displacement must be in [0, 1]')
    if type(out['lookback_years']) is not int or out['lookback_years'] < 1:
        raise ValueError('lookback_years must be a positive integer')
    if type(out['max_gap_days']) is not int or out['max_gap_days'] < 1:
        raise ValueError('max_gap_days must be a positive integer')
    if not 0 < out['auxiliary_ridge'] <= .1:
        raise ValueError('auxiliary_ridge must be in (0, .1]')
    if out['economic_mode'] not in ('none', 'scalar', 'auxiliary_gate', 'factor_bins'):
        raise ValueError('Unknown economic_mode')
    if not 0 < out['economic_ridge'] <= 1 or not 0 < out['utility_strength'] <= 100:
        raise ValueError('Invalid economic regularization/utility strength')
    if not 0 < out['max_gate'] <= 5:
        raise ValueError('max_gate must be in (0, 5]')
    return out


def _design(frame, factors, directions, auxiliaries):
    z = frame[list(factors)].to_numpy(float) * np.asarray([directions[f] for f in factors])
    aux = frame[list(auxiliaries)].to_numpy(float)
    return np.column_stack([z, aux]), z


def fit(history, *, factors, directions, cutoff, params=None, output=None, seed=7):
    """Fit on settled eligible observations strictly before ``cutoff``.

    ``history`` is ResearchData, or a DataFrame containing observed eligibility,
    ``label_valid`` and ``label_end``. Target values are used only if economic
    gating is enabled.
    All auxiliary names declared by ResearchData are included, without outcome-
    based feature selection. Optional economic gates read settled target values
    but multiply only the corresponding factor's own reconstruction correction.
    For DataFrames the public three auxiliary names are used if present.
    ``seed`` is recorded; estimation is deterministic.
    """
    factors = _validate(factors, directions)
    params = _parameters(params)
    cutoff = pd.Timestamp(cutoff)
    start = max(pd.Timestamp('2019-01-01'), cutoff-pd.DateOffset(years=params['lookback_years']))
    if hasattr(history, 'supervised'):
        train = history.supervised(cutoff, start=start)
        auxiliaries = tuple(history.features)
    else:
        source = _frame(history)
        if not {'eligible', 'label_valid', 'label_end'} <= set(source):
            raise ValueError('Fitting requires explicit settled-label metadata')
        dates = pd.to_datetime(source.date)
        settled = pd.to_datetime(source.label_end) < cutoff
        mask = (dates >= start) & (dates < cutoff) & settled
        mask &= source.eligible.astype(bool) & source.label_valid.astype(bool)
        train = source.loc[mask].copy()
        auxiliaries = tuple(x for x in ('regime', 'liquidity', 'volatility') if x in source)
    if train.empty:
        raise ValueError('No settled training observations before cutoff')
    _check(train, factors+auxiliaries)
    if not (pd.to_datetime(train.label_end) < cutoff).all():
        raise ValueError('Unsettled fitting row')
    design, original = _design(train, factors, directions, auxiliaries)
    mean = design.mean(axis=0)
    scale = np.ones(design.shape[1])
    if auxiliaries:
        scale[len(factors):] = np.maximum(design[:, len(factors):].std(axis=0), 1e-8)
    centered = (design-mean)/scale
    covariance = centered.T @ centered/len(centered)
    # Independent zero-mean noise cancels from the input/target cross moment;
    # it contributes sigma^2 only to factor-input diagonal second moments.
    penalty = np.full(len(mean), params['auxiliary_ridge'])
    penalty[:len(factors)] = params['noise_sigma']**2
    if params['noise_sigma'] == 0:
        # The exact clean-input recovery solution is identity, even if duplicate
        # factor columns make the covariance rank deficient.
        coefficient = np.zeros((len(mean), len(factors)))
        coefficient[:len(factors)] = np.eye(len(factors))
    else:
        coefficient = np.linalg.solve(covariance+np.diag(penalty), covariance[:, :len(factors)])
    economic_coefficient = None
    if params['economic_mode'] != 'none':
        target = train.target.to_numpy(float)
        if not np.isfinite(target).all():
            raise ValueError('Economic fitting requires finite settled target values')
        # Daily standardization removes the market-wide opening return and
        # bounds rare stock events. It is a training surrogate only: candidate
        # selection still uses the actual paid-cost execution path.
        y = pd.Series(target, index=train.index)
        centered_y = y-y.groupby(train.date).transform('mean')
        scale_y = centered_y.groupby(train.date).transform('std').clip(lower=1e-8)
        utility = (centered_y/scale_y).clip(-3, 3).to_numpy()
        recovered = centered @ coefficient+mean[:len(factors)]
        delta = np.clip(recovered-original, -params['max_displacement'], params['max_displacement'])
        economic_rows = []
        for j in range(len(factors)):
            basis = _gate_basis(params['economic_mode'], original[:, j], centered[:, len(factors):])
            correction_basis = basis*delta[:, j:j+1]
            moment = correction_basis.T @ correction_basis/len(train)
            reward = correction_basis.T @ utility/len(train)
            prior = np.ones(basis.shape[1]) if params['economic_mode'] == 'factor_bins' else np.r_[1., np.zeros(basis.shape[1]-1)]
            ridge = params['economic_ridge']
            weights = np.linalg.solve(moment+ridge*np.eye(len(prior)),
                params['utility_strength']*reward+ridge*prior)
            economic_rows.append(weights)
        economic_coefficient = np.asarray(economic_rows)
    settings = {
        'method': 'profit_selected_factor_recovery', 'params': params,
        'factors': list(factors), 'directions': {f: int(directions[f]) for f in factors},
        'auxiliaries': list(auxiliaries), 'seed': seed,
        'cutoff': str(cutoff.date()), 'requested_start': str(start.date()),
        'training_start': str(pd.to_datetime(train.date).min().date()),
        'training_end': str(pd.to_datetime(train.date).max().date()),
        'latest_label_end': str(pd.to_datetime(train.label_end).max().date()),
        'training_rows': len(train), 'training_dates': int(train.date.nunique()),
        'training_loss': 'exact expected independent Gaussian-corruption reconstruction MSE',
        'selection_objective': 'shared evaluator net compounded return across all original factor accounts',
        'uses_target_values': params['economic_mode'] != 'none',
        'economic_objective': ('none' if params['economic_mode'] == 'none' else
            'maximize standardized settled-return times own reconstruction correction, minus correction variance and ridge distance from unit recovery gate'),
        'economic_identity_constraint': 'each head gates only recovered_A-original_A; a zero reconstruction disagreement forces exact original_A regardless of return model',
        'economic_utility_target': 'training-date cross-sectional demeaned and standardized settled target, clipped to [-3,3]',
        'economic_gate_basis': ('five one-hot bins of oriented own factor with boundaries [-0.6,-0.2,0.2,0.6]'
            if params['economic_mode'] == 'factor_bins' else params['economic_mode']),
        'settlement': 'date < cutoff and label_end < cutoff; eligible and label_valid',
        'factor_identity': 'own oriented measurement plus bounded joint reconstruction displacement; temporal filter uses same factor only',
        'observation_orientation': 'stored native factor multiplied by fixed public direction',
        'temporal_rule': 'causal same-factor EWMA; reset after max_gap_days without eligible measurement',
        'training_provenance': getattr(history, 'provenance', {}),
    }
    model = ProfitRecoveryModel(factors, {f: int(directions[f]) for f in factors},
                                auxiliaries, mean, scale, coefficient, settings, economic_coefficient)
    if output is not None:
        save(model, output)
    return model


def _gate_basis(mode, own, auxiliary):
    if mode == 'scalar':
        return np.ones((len(own), 1))
    if mode == 'factor_bins':
        return np.eye(5)[np.searchsorted([-.6, -.2, .2, .6], own)]
    if mode == 'auxiliary_gate':
        return np.column_stack([np.ones(len(own)), own, np.abs(own), auxiliary])
    raise ValueError('Unknown economic gate basis')


def _recover(model, frame):
    design, original = _design(frame, model.factors, model.directions, model.auxiliaries)
    recovered = ((design-model.mean)/model.scale) @ model.coefficient+model.mean[:len(model.factors)]
    maximum = model.settings['params']['max_displacement']
    delta = np.clip(recovered-original, -maximum, maximum)
    if model.economic_coefficient is not None:
        params = model.settings['params']
        auxiliary = ((design-model.mean)/model.scale)[:, len(model.factors):]
        for j in range(len(model.factors)):
            basis = _gate_basis(params['economic_mode'], original[:, j], auxiliary)
            gate = np.clip(basis @ model.economic_coefficient[j], -params['max_gate'], params['max_gate'])
            delta[:, j] *= gate
    return original+np.clip(delta, -maximum, maximum)


def predict(model, observations, *, factors, directions, history=None):
    """Return keyed oriented factors; temporal state is causal and call-local.

    Pass earlier observed history to warm the first prediction. History at or
    after the first requested date is ignored, preventing overlap/forward use.
    Appending later requested dates cannot change an earlier prediction.
    """
    factors = _validate(factors, directions)
    if factors != model.factors or any(directions[f] != model.directions[f] for f in factors):
        raise ValueError('Prediction factor order/directions differ from fitted model')
    frame = _frame(observations).copy()
    _check(frame, factors+model.auxiliaries)
    if frame.empty:
        return frame[KEYS+list(factors)].copy()
    result = frame[KEYS].copy()
    persistence = model.settings['params']['persistence']
    if persistence == 0:
        result[list(factors)] = _recover(model, frame)
        return result
    if 'eligible' not in frame:
        raise ValueError('Temporal recovery requires observed eligibility')
    pieces = [frame]
    if history is not None:
        past = _frame(history)
        if 'eligible' not in past:
            raise ValueError('History requires observed eligibility')
        # Calendar truncation is deterministic and leaves at least many EWMA
        # half-lives for the bounded candidate persistence values.
        first = pd.to_datetime(frame.date).min()
        past = past.loc[(pd.to_datetime(past.date) < first)
                        & (pd.to_datetime(past.date) >= first-pd.Timedelta(days=120))]
        _check(past, factors+model.auxiliaries)
        pieces.insert(0, past)
    combined = pd.concat(pieces, ignore_index=True)
    combined.date = pd.to_datetime(combined.date)
    combined = combined.sort_values(['asset', 'date']).reset_index(drop=True)
    values = _recover(model, combined)
    smoothed = values.copy()
    max_gap = model.settings['params']['max_gap_days']
    for _, group in combined.groupby('asset', sort=False):
        valid = group.index[group.eligible.astype(bool)].to_numpy()
        if not len(valid):
            continue
        dates = combined.loc[valid, 'date']
        segment = dates.diff().dt.days.gt(max_gap).cumsum()
        table = pd.DataFrame(values[valid], index=valid)
        for _, chunk in table.groupby(segment.to_numpy(), sort=False):
            smoothed[chunk.index] = chunk.ewm(alpha=1-persistence, adjust=False).mean().to_numpy()
    estimate = combined[KEYS].copy()
    estimate[list(factors)] = smoothed
    return result.merge(estimate, on=KEYS, how='left', validate='one_to_one')[KEYS+list(factors)]


def save(model, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'settings.json').write_text(json.dumps(model.settings, indent=2, default=str)+'\n')
    arrays = dict(mean=model.mean, scale=model.scale, coefficient=model.coefficient)
    if model.economic_coefficient is not None:
        arrays['economic_coefficient'] = model.economic_coefficient
        pd.DataFrame(model.economic_coefficient, index=model.factors).rename_axis('factor').to_csv(
            output/'economic_gate_coefficients.csv')
    np.savez_compressed(output/'model.npz', **arrays)


def load(output):
    output = Path(output)
    settings = json.loads((output/'settings.json').read_text())
    with np.load(output/'model.npz') as arrays:
        return ProfitRecoveryModel(tuple(settings['factors']), settings['directions'],
            tuple(settings['auxiliaries']), arrays['mean'], arrays['scale'],
            arrays['coefficient'], settings,
            arrays['economic_coefficient'] if 'economic_coefficient' in arrays else None)
