"""Identity-anchored recovery from a factor's target-blind contemporaneous peers.

The peer regression estimates the *observed* channel's shared content, not an
identified latent financial truth. Forward reconstruction reliability controls
its influence; one settled 2023 validation choice can retain complete identity.
Only that choice uses outcomes. Prediction is a fixed, current-observation map.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd

KEYS = ['date', 'asset']
GAMMAS = (0., .1, .25, .5)
RIDGE = .02
ALIAS_CORRELATION = .995
MAX_TRAIN_ROWS = 150_000
MAX_DIAGNOSTIC_ROWS = 30_000
PREDICTION_BATCH_ROWS = 8192
POLYNOMIAL_DEGREES = (1, 2, 3)
HAC_LAGS = 20


@dataclass
class PeerReconstructor:
    target_mean: np.ndarray
    basis_mean: np.ndarray
    basis_scale: np.ndarray
    coefficient: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alias: np.ndarray


@dataclass
class MeasurementModel:
    factors: tuple[str, ...]
    directions: dict[str, int]
    reconstructor: PeerReconstructor
    reliability: np.ndarray
    gamma: float
    settings: dict


def _observations(data):
    frame = data if isinstance(data, pd.DataFrame) else data.observations
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('Expected ResearchData or an observation DataFrame')
    return frame


def _factors(factors, directions):
    factors = tuple(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError('Supply distinct nonempty factor names')
    if any(directions.get(name) not in (-1, 1) for name in factors):
        raise ValueError('Supply an explicit +1/-1 direction for each factor')
    return factors


def _check(frame, factors, *, fitting=False):
    required = KEYS + list(factors) + (['eligible'] if fitting else [])
    if not frame.columns.is_unique or not set(required) <= set(frame):
        raise ValueError('Missing or duplicate observation columns')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate observation keys')
    dates = pd.to_datetime(frame.date, errors='raise')
    if dates.isna().any() or not frame.asset.map(lambda x: isinstance(x, str)).all():
        raise ValueError('Invalid observation dates or asset identifiers')
    if not np.isfinite(frame[list(factors)].to_numpy(float)).all():
        raise ValueError('Nonfinite factor observations')
    if fitting and not frame.eligible.isin([False, True, 0, 1]).all():
        raise ValueError('Invalid observed eligibility')
    if 'feature_date' in frame:
        known = pd.to_datetime(frame.feature_date, errors='raise')
        if known.isna().any() or not (known < dates).all():
            raise ValueError('Observation feature_date must precede decision date')


def _period(data, factors, start, stop):
    frame = _observations(data)
    # Check only the permitted decision-date interval, including ineligible rows.
    dates = pd.to_datetime(frame.date, errors='raise')
    frame = frame.loc[(dates >= pd.Timestamp(start)) & (dates < pd.Timestamp(stop))]
    _check(frame, factors, fitting=True)
    frame = frame.loc[frame.eligible.astype(bool)].copy()
    frame['date'] = pd.to_datetime(frame.date)
    frame = frame.sort_values(KEYS).reset_index(drop=True)
    if frame.empty:
        raise ValueError('No eligible observations in the permitted interval')
    return frame


def _values(frame, factors, directions):
    return frame[list(factors)].to_numpy(float) * np.asarray(
        [directions[name] for name in factors], dtype=float)


def _sample(frame, maximum, seed):
    if len(frame) <= maximum:
        return frame
    indices = np.sort(np.random.default_rng(seed).choice(len(frame), maximum, replace=False))
    return frame.iloc[indices].reset_index(drop=True)


def _basis(values):
    return np.concatenate([values ** degree for degree in POLYNOMIAL_DEGREES], axis=1)


def _fit_reconstructor(values):
    """Fit each channel without its own powers or near-mechanical aliases."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not len(values):
        raise ValueError('Nonempty matrix required for peer reconstruction')
    n, channels = values.shape
    target_mean = values.mean(axis=0)
    centered = values - target_mean
    scale = np.sqrt(np.mean(centered * centered, axis=0))
    covariance = (centered.T @ centered) / n
    correlation = covariance / np.maximum(np.outer(scale, scale), 1e-20)
    alias = np.abs(correlation) >= ALIAS_CORRELATION
    np.fill_diagonal(alias, True)
    design = _basis(values)
    basis_mean = design.mean(axis=0)
    basis_scale = design.std(axis=0)
    basis_scale = np.where(basis_scale > 1e-10, basis_scale, 1.)
    design = (design - basis_mean) / basis_scale
    gram = (design.T @ design) / n
    cross = (design.T @ centered) / n
    coefficient = np.zeros((design.shape[1], channels))
    for target in range(channels):
        keep = np.flatnonzero(np.tile(~alias[target], len(POLYNOMIAL_DEGREES)))
        if len(keep) and scale[target] > 1e-10:
            system = gram[np.ix_(keep, keep)].copy()
            system.flat[::len(keep)+1] += RIDGE
            coefficient[keep, target] = np.linalg.solve(system, cross[keep, target])
    return PeerReconstructor(target_mean, basis_mean, basis_scale, coefficient,
                             values.min(axis=0), values.max(axis=0), alias)


def _peer_values(reconstructor, values):
    result = np.empty_like(values)
    for start in range(0, len(values), PREDICTION_BATCH_ROWS):
        stop = start+PREDICTION_BATCH_ROWS
        design = (_basis(values[start:stop])-reconstructor.basis_mean) / reconstructor.basis_scale
        view = reconstructor.target_mean + design @ reconstructor.coefficient
        result[start:stop] = np.clip(view, reconstructor.lower, reconstructor.upper)
    return result


def _repaired(model, values, gamma=None):
    gamma = model.gamma if gamma is None else float(gamma)
    if gamma == 0.:
        return values.copy()
    weight = gamma * model.reliability
    return values + weight * (_peer_values(model.reconstructor, values)-values)


def _forward_reliability(train_frame, factors, directions, seed):
    squared_error = np.zeros(len(factors))
    baseline_error = np.zeros(len(factors))
    records = []
    heldout_rows = 0
    for year in (2020, 2021, 2022):
        prior = train_frame[train_frame.date < pd.Timestamp(year, 1, 1)]
        heldout = train_frame[train_frame.date.dt.year == year]
        if prior.empty or heldout.empty:
            continue
        used = _sample(prior, MAX_TRAIN_ROWS, seed+year)
        prior_values = _values(used, factors, directions)
        values = _values(heldout, factors, directions)
        fitted = _fit_reconstructor(prior_values)
        error = np.sum((_peer_values(fitted, values)-values)**2, axis=0)
        baseline = np.sum((values-fitted.target_mean)**2, axis=0)
        squared_error += error
        baseline_error += baseline
        heldout_rows += len(heldout)
        for j, name in enumerate(factors):
            records.append(dict(heldout_year=year, factor=name, train_rows=len(used),
                heldout_rows=len(heldout), mse=float(error[j]/len(heldout)),
                causal_mean_mse=float(baseline[j]/len(heldout)),
                reconstruction_r2=float(1.-error[j]/baseline[j]) if baseline[j] > 1e-20 else 0.))
    r2 = np.divide(squared_error, baseline_error, out=np.ones_like(squared_error),
                   where=baseline_error > 1e-20)
    r2 = 1.-r2
    return np.clip(r2, 0., 1.), r2, records, heldout_rows


def _validation_labels(validation, validation_frame):
    """Mirror ResearchData.supervised with strictly settled, bounded labels.

    Slice outcome keys to the permitted observation dates *before* consulting
    target/label validity. No outcome at a 2024+ decision date is read.
    """
    if isinstance(validation, pd.DataFrame):
        raise TypeError('Validation requires ResearchData with explicit settled outcomes')
    outcomes = validation.outcomes
    if not isinstance(outcomes, pd.DataFrame) or not set(KEYS + [
            'target', 'label_end', 'label_valid']) <= set(outcomes):
        raise ValueError('Validation requires target, label_end, label_valid')
    dates = pd.to_datetime(outcomes.date, errors='raise')
    permitted = outcomes.loc[(dates >= pd.Timestamp('2023-01-01')) &
                             (dates < pd.Timestamp('2024-01-01'))]
    permitted = permitted[KEYS + ['target', 'label_end', 'label_valid']].copy()
    permitted['date'] = pd.to_datetime(permitted.date)
    if permitted.duplicated(KEYS).any():
        raise ValueError('Duplicate validation outcome keys')
    permitted['label_end'] = pd.to_datetime(permitted.label_end, errors='raise')
    if permitted.label_end.isna().any() or not (permitted.label_end > permitted.date).all():
        raise ValueError('Invalid validation label settlement timestamps')
    if not permitted.label_valid.isin([False, True, 0, 1]).all():
        raise ValueError('Invalid validation label validity')
    settled = permitted[(permitted.label_end < pd.Timestamp('2024-01-01')) &
                         permitted.label_valid.astype(bool)]
    frame = validation_frame.merge(settled, on=KEYS, how='inner', validate='one_to_one')
    if not np.isfinite(frame.target.to_numpy(float)).all():
        raise ValueError('Nonfinite settled validation targets')
    return frame


def _daily_rank_ic(frame, values):
    """Equal-date, equal-factor Spearman IC, with standard average tie ranks."""
    dates, average, per_factor = [], [], []
    target = frame.target.to_numpy(float)
    for date, loc in frame.groupby('date', sort=True).indices.items():
        if len(loc) < 3:
            continue
        ranked = pd.DataFrame(values[loc]).rank(method='average').to_numpy(float, copy=True)
        y = pd.Series(target[loc]).rank(method='average').to_numpy(float, copy=True)
        ranked -= ranked.mean(axis=0)
        y -= y.mean()
        denominator = np.sqrt(np.sum(ranked*ranked, axis=0) * np.dot(y, y))
        valid = denominator > 1e-20
        if not valid.any():
            continue
        correlations = np.divide(ranked.T @ y, denominator,
                                 out=np.zeros(values.shape[1]), where=valid)
        # Constants carry zero information rather than changing factor weights.
        dates.append(date)
        average.append(float(correlations.mean()))
        per_factor.append(correlations)
    return np.asarray(dates), np.asarray(average), np.asarray(per_factor)


def _hac_standard_error(difference):
    difference = np.asarray(difference, dtype=float)
    n = len(difference)
    if n < 2:
        return 0.
    centered = difference-difference.mean()
    variance = np.dot(centered, centered)/n
    for lag in range(1, min(HAC_LAGS, n-1)+1):
        variance += 2.*(1.-lag/(min(HAC_LAGS, n-1)+1.))*np.dot(
            centered[lag:], centered[:-lag])/n
    return float(np.sqrt(max(variance, 0.)/n))


def _select_gamma(model, frame, factors, directions):
    values = _values(frame, factors, directions)
    daily, means, factor_ics = [], [], []
    dates = np.asarray([])
    for gamma in GAMMAS:
        dates, candidate_daily, candidate_factors = _daily_rank_ic(
            frame, _repaired(model, values, gamma))
        daily.append(candidate_daily)
        factor_ics.append(candidate_factors)
        means.append(float(candidate_daily.mean()) if len(candidate_daily) else 0.)
    best = int(np.argmax(means))
    records = []
    selected = 0
    selection_made = False
    for i, gamma in enumerate(GAMMAS):
        difference = daily[best]-daily[i]
        se = _hac_standard_error(difference)
        gap = means[best]-means[i]
        within = gap <= se+1e-14
        if within and not selection_made and len(dates) >= 20:
            selected, selection_made = i, True
        records.append(dict(gamma=gamma, validation_mean_rank_ic=means[i],
            validation_dates=len(dates), gap_to_best=gap,
            paired_hac_standard_error=se, within_one_standard_error=within))
    for i, record in enumerate(records):
        record['selected'] = i == selected
    daily_table = pd.DataFrame({'date': dates})
    for gamma, value in zip(GAMMAS, daily):
        daily_table[f'gamma_{gamma:g}'] = value
    factor_table = pd.DataFrame({'factor': factors})
    for gamma, value in zip(GAMMAS, factor_ics):
        factor_table[f'gamma_{gamma:g}'] = value.mean(axis=0) if len(value) else 0.
    return GAMMAS[selected], records, daily_table, factor_table


def fit(train, validation, *, factors, directions, output, seed=7):
    """Fit 2019–2022 peer views; choose only correction strength on settled 2023.

    ``train.outcomes`` is never accessed. The validation label cutoff is strict:
    label_end < 2024-01-01. Extra observations outside these periods are unused.
    Returned outputs are in the explicitly supplied oriented factor convention.
    """
    started = time.monotonic()
    factors = _factors(factors, directions)
    train_frame = _period(train, factors, '2019-01-01', '2023-01-01')
    validation_frame = _period(validation, factors, '2023-01-01', '2024-01-01')
    labels = _validation_labels(validation, validation_frame)
    reliability, r2, fold_records, heldout_rows = _forward_reliability(
        train_frame, factors, directions, seed)
    used = _sample(train_frame, MAX_TRAIN_ROWS, seed)
    reconstructor = _fit_reconstructor(_values(used, factors, directions))
    model = MeasurementModel(factors, {f: int(directions[f]) for f in factors},
                             reconstructor, reliability, 0., {})
    gamma, candidates, daily, factor_ic = _select_gamma(model, labels, factors, directions)
    model.gamma = gamma
    settings = dict(method='refined_measurement_recovery', seed=int(seed),
        factors=list(factors), directions=model.directions,
        output_orientation='native factor value times supplied fixed direction',
        inputs='supplied contemporaneous factors only; eligibility for fitting rows',
        polynomial_degrees=list(POLYNOMIAL_DEGREES), ridge=RIDGE,
        alias_abs_correlation=ALIAS_CORRELATION,
        gamma_candidates=list(GAMMAS), selected_gamma=gamma,
        correction_weight=(gamma*reliability).tolist(),
        forward_reconstruction_r2=r2.tolist(), reliability=reliability.tolist(),
        target_blind=True, minimum_original_factor_loading=.5,
        reliability_definition='forward observed-factor R-squared clipped to [0,1]; not natural-noise variance',
        validation_objective='equal-date, equal-factor mean Spearman IC',
        validation_selection='smallest gamma within one paired Newey-West SE of best; identity if <20 usable dates',
        hac_max_lags=HAC_LAGS, candidate_count=len(GAMMAS),
        label_cutoff='2024-01-01, strict label_end < cutoff and decision date in 2023',
        uses_training_outcomes=False, uses_validation_outcomes=True,
        uses_auxiliary_covariates=False, uses_execution_returns=False,
        train_start=str(train_frame.date.min().date()),
        train_end=str(train_frame.date.max().date()),
        train_eligible_rows=len(train_frame), train_fit_rows=len(used),
        validation_start=str(validation_frame.date.min().date()),
        validation_end=str(validation_frame.date.max().date()),
        validation_eligible_rows=len(validation_frame), validation_settled_rows=len(labels),
        forward_heldout_rows=heldout_rows,
        max_train_rows=MAX_TRAIN_ROWS, max_diagnostic_rows=MAX_DIAGNOSTIC_ROWS,
        prediction_batch_rows=PREDICTION_BATCH_ROWS,
        train_provenance=getattr(train, 'provenance', {}),
        validation_provenance=getattr(validation, 'provenance', {}),
        reference_limitation='peer reconstructions and synthetic-noise diagnostics target observed A, not latent financial truth',
        prediction='fixed current-row map; no outcomes, no history, no date/asset features',
        elapsed_fit_seconds=time.monotonic()-started)
    model.settings = settings
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'settings.json').write_text(json.dumps(settings, indent=2, default=str)+'\n')
    pd.DataFrame(fold_records).to_csv(output/'forward_reconstruction.csv', index=False)
    pd.DataFrame(candidates).to_csv(output/'validation_candidates.csv', index=False)
    daily.to_csv(output/'validation_daily_ic.csv', index=False)
    factor_ic.to_csv(output/'validation_factor_ic.csv', index=False)
    aliases = [dict(factor=factors[j], excluded_peer=factors[k])
               for j in range(len(factors)) for k in range(len(factors))
               if j != k and reconstructor.alias[j, k]]
    pd.DataFrame(aliases, columns=['factor', 'excluded_peer']).to_csv(
        output/'excluded_aliases.csv', index=False)
    pd.concat([recovery_diagnostics(model, used, factors=factors, directions=directions,
                    split='train', seed=seed+31),
               recovery_diagnostics(model, validation_frame, factors=factors, directions=directions,
                    split='validation', seed=seed+32)]).to_csv(
                        output/'controlled_recovery_mse.csv', index=False)
    with (output/'model.pkl').open('wb') as stream:
        pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return model


def _model_request(model, factors, directions):
    factors = _factors(factors, directions)
    if factors != model.factors:
        raise ValueError('Factor order must match the fitted factor order')
    if any(directions[f] != model.directions[f] for f in factors):
        raise ValueError('Directions must match the fitted directions')
    return factors


def predict(model, observations, *, factors, directions, history=None):
    """Preserve every supplied row and factor; use only its current observations."""
    factors = _model_request(model, factors, directions)
    frame = _observations(observations)
    _check(frame, factors)
    result = frame[KEYS].copy()
    values = np.empty((len(frame), len(factors)), dtype=float)
    for start in range(0, len(frame), PREDICTION_BATCH_ROWS):
        stop = start+PREDICTION_BATCH_ROWS
        values[start:stop] = _repaired(model, _values(frame.iloc[start:stop], factors, directions))
    result[list(factors)] = values
    return result[KEYS+list(factors)]


def recovery_diagnostics(model, observations, *, factors, directions,
                         split='test', seed=7001):
    """Controlled recovery and real-input distortion; neither selects weights."""
    factors = _model_request(model, factors, directions)
    frame = _observations(observations)
    _check(frame, factors)
    if 'eligible' in frame:
        frame = frame.loc[frame.eligible.astype(bool)]
    frame = _sample(frame, MAX_DIAGNOSTIC_ROWS, seed)
    if frame.empty:
        raise ValueError('No eligible observations for recovery diagnostics')
    reference = _values(frame, factors, directions)
    rng = np.random.default_rng(seed)
    rows = []
    for sigma in (0., .3):
        inputs = reference.copy()
        if sigma:
            inputs += rng.normal(0., sigma, reference.shape)
        for estimator, estimate in [('identity', inputs),
                                    ('refined_peer_recovery', _repaired(model, inputs))]:
            error = np.mean((estimate-reference)**2, axis=0)
            common = dict(split=split, estimator=estimator, sigma=sigma,
                rows=len(frame), channels=len(factors),
                reference='original observed factors; not latent financial truth',
                purpose='sigma0_input_distortion' if sigma == 0 else 'controlled_noise_recovery')
            rows.append(dict(common, factor='__mean__', mse=float(error.mean())))
            rows.extend(dict(common, factor=f, mse=float(e)) for f, e in zip(factors, error))
    return pd.DataFrame(rows)
