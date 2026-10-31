"""Meta-SGD repair with exact gradients of settled-history rank regression.

There is one shared 12-coordinate initialization and one shared vector of
positive inner learning rates.  A factor's identity is never a model input.
Daily sufficient statistics preserve the squared-loss objective exactly and
permit differentiating all three inner updates with small NumPy matrices.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.data_provider import FUTURE, KEYS, ResearchData

BASIS = ('x', 'x2', 'x3', 'x_l', 'x_v', 'x_r', 'x_l2', 'x_v2',
         'x_l_v', 'x_l_r', 'x_v_r', 'x3_r')
HELD_OUT_FAMILIES = {
    'shadow_range': ('KLEN', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'HIGH0', 'LOW0'),
    'volume': ('VMA5', 'VSTD5', 'WVMA5', 'VSUMP5', 'VSUMN5', 'VSUMD5'),
}
HELD_OUT_FACTORS = frozenset(f for family in HELD_OUT_FAMILIES.values() for f in family)
SUPPORT_DAYS = 63
QUERY_DAYS = 21
INNER_STEPS = 3
INNER_RIDGE = 1e-3
ALPHA_MIN = 1e-4
ALPHA_MAX = .5
MAX_UPDATES = 1500
BATCH_SIZE = 8
VALIDATE_EVERY = 50
PATIENCE = 6
OUTER_RATE = .01
GRADIENT_CLIP = 1.
THETA_CLIP = 3.
MIN_IMPROVEMENT = 1e-7


def _threads():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=2)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n')


def _selected(factors, directions):
    factors = list(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError('Select distinct factors for Meta-SGD')
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError('Meta-SGD requires the common explicit +/-1 directions')
    return factors, np.array([directions[f] for f in factors], dtype=float)


def _observations(data, factors):
    frame = data.observations if isinstance(data, ResearchData) else data
    required = KEYS + ['eligible', 'regime', 'liquidity', 'volatility'] + list(factors)
    if not set(required).issubset(frame):
        raise ValueError(f'Missing Meta-SGD observations: {sorted(set(required)-set(frame))}')
    if set(frame) & FUTURE:
        raise ValueError('Prediction observations must exclude future outcomes')
    frame = frame.reset_index(drop=True).copy()
    frame['date'] = pd.to_datetime(frame.date)
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Meta-SGD observations have missing or duplicate keys')
    if not frame.eligible.isin([False, True, 0, 1]).all():
        raise ValueError('Meta-SGD requires a binary eligible indicator')
    frame['eligible'] = frame.eligible.astype(bool)
    if not np.isfinite(frame[list(factors)+['regime', 'liquidity', 'volatility']].to_numpy(float)).all():
        raise ValueError('Meta-SGD observations must be finite')
    return frame


def _basis(day, factors, signs):
    """Shape (factors, stocks, coordinates), centered using eligible stocks."""
    x = day[list(factors)].to_numpy(float).T * signs[:, None]
    l = day.liquidity.to_numpy(float)[None, :]
    v = day.volatility.to_numpy(float)[None, :]
    r = np.sign(day.regime.to_numpy(float))[None, :]
    x2, x3 = x*x, x*x*x
    values = np.stack((x, x2, x3, x*l, x*v, x*r, x*l*l, x*v*v,
                       x*l*v, x*l*r, x*v*r, x3*r), axis=-1)
    eligible = day.eligible.to_numpy(bool)
    if eligible.any():
        values -= values[:, eligible].mean(axis=1, keepdims=True)
    return values


@dataclass
class DailyStatistics:
    dates: pd.DatetimeIndex
    label_ends: pd.DatetimeIndex
    covariance: np.ndarray
    cross: np.ndarray
    target_square: np.ndarray
    counts: np.ndarray


def _daily_statistics(observations, outcomes, factors, signs):
    frame = observations.merge(outcomes[KEYS+['target', 'label_end', 'label_valid']],
                               on=KEYS, validate='one_to_one', how='left')
    frame['label_end'] = pd.to_datetime(frame.label_end)
    if frame[['label_end', 'target', 'label_valid']].isna().any().any():
        raise ValueError('Missing supervised outcomes for Meta-SGD')
    if not (frame.label_end > frame.date).all():
        raise ValueError('Every Meta-SGD label_end must be strictly after its date')
    if not np.isfinite(frame.target.to_numpy(float)).all():
        raise ValueError('Meta-SGD training targets must be finite')
    dates, ends, covariances, crosses, squares, counts = [], [], [], [], [], []
    for date, day in frame.groupby('date', sort=True):
        valid = (day.eligible & day.label_valid.astype(bool)).to_numpy()
        n = int(valid.sum())
        if n < 2:
            continue
        # Center each basis on eligible observations before excluding bad labels.
        design = _basis(day, factors, signs)[:, valid, :]
        ranks = day.loc[valid, 'target'].rank(method='average').to_numpy(float)
        target = 2*(ranks-1)/(n-1)-1
        target -= target.mean()
        covariances.append(np.matmul(design.transpose(0, 2, 1), design)/n)
        crosses.append(np.matmul(design.transpose(0, 2, 1), target)/n)
        squares.append(float(target @ target/n))
        dates.append(date)
        ends.append(day.loc[valid, 'label_end'].max())
        counts.append(n)
    shape = (0, len(factors), len(BASIS))
    return DailyStatistics(pd.DatetimeIndex(dates), pd.DatetimeIndex(ends),
        np.asarray(covariances) if dates else np.empty(shape+(len(BASIS),)),
        np.asarray(crosses) if dates else np.empty(shape),
        np.asarray(squares), np.asarray(counts, dtype=int))


@dataclass
class Tasks:
    support_covariance: np.ndarray
    support_cross: np.ndarray
    query_covariance: np.ndarray
    query_cross: np.ndarray
    query_square: np.ndarray
    records: list[dict]

    def take(self, indices):
        indices = np.asarray(indices, dtype=int)
        return Tasks(self.support_covariance[indices], self.support_cross[indices],
                     self.query_covariance[indices], self.query_cross[indices],
                     self.query_square[indices], [self.records[i] for i in indices])

    def __len__(self):
        return len(self.query_square)


def _tasks(statistics, factors, split, start, cutoff):
    """Historical months, each followed by exactly 21 supervised query days."""
    records, support_cov, support_xy, query_cov, query_xy, query_y2 = [], [], [], [], [], []
    start, cutoff = pd.Timestamp(start), pd.Timestamp(cutoff)
    months = pd.period_range(start.to_period('M'), (cutoff-pd.Timedelta(1, 'D')).to_period('M'), freq='M')
    for month in months:
        decision = month.start_time
        support = np.flatnonzero((statistics.dates < decision) &
                                 (statistics.label_ends < decision))[-SUPPORT_DAYS:]
        query = np.flatnonzero((statistics.dates >= max(decision, start)) &
                               (statistics.dates < cutoff) &
                               (statistics.label_ends < cutoff))[:QUERY_DAYS]
        if len(support) != SUPPORT_DAYS or len(query) != QUERY_DAYS:
            continue
        if not (statistics.label_ends[support] < decision).all():
            raise AssertionError('Unsettled Meta-SGD support label')
        for j, factor in enumerate(factors):
            support_cov.append(statistics.covariance[support, j].mean(axis=0))
            support_xy.append(statistics.cross[support, j].mean(axis=0))
            query_cov.append(statistics.covariance[query, j].mean(axis=0))
            query_xy.append(statistics.cross[query, j].mean(axis=0))
            query_y2.append(float(statistics.target_square[query].mean()))
            family = next((name for name, fs in HELD_OUT_FAMILIES.items() if factor in fs), 'seen')
            records.append(dict(split=split, month=str(month), factor=factor, family=family,
                used_for_meta_update=(split == 'train' and family == 'seen'),
                used_for_early_stopping=(split == 'validation' and family == 'seen'),
                decision=str(decision.date()), support_start=str(statistics.dates[support[0]].date()),
                support_end=str(statistics.dates[support[-1]].date()), support_days=len(support),
                support_label_end_max=str(statistics.label_ends[support].max().date()),
                query_start=str(statistics.dates[query[0]].date()),
                query_end=str(statistics.dates[query[-1]].date()), query_days=len(query),
                query_label_end_max=str(statistics.label_ends[query].max().date())))
    return Tasks(np.asarray(support_cov), np.asarray(support_xy), np.asarray(query_cov),
                 np.asarray(query_xy), np.asarray(query_y2), records)


def _rates(raw_alpha):
    sigmoid = 1/(1+np.exp(-np.clip(raw_alpha, -40, 40)))
    return ALPHA_MIN+(ALPHA_MAX-ALPHA_MIN)*sigmoid, (ALPHA_MAX-ALPHA_MIN)*sigmoid*(1-sigmoid)


def _adapt(theta0, alpha, covariance, cross):
    theta = np.broadcast_to(theta0, np.asarray(cross).shape).copy()
    hessian = covariance + INNER_RIDGE*np.eye(len(BASIS))
    for _ in range(INNER_STEPS):
        gradient = np.einsum('...ij,...j->...i', hessian, theta)-cross
        theta -= alpha*gradient
    return theta


def _query_losses(theta0, raw_alpha, tasks):
    alpha, _ = _rates(raw_alpha)
    theta = _adapt(theta0, alpha, tasks.support_covariance, tasks.support_cross)
    return .5*np.einsum('bi,bij,bj->b', theta, tasks.query_covariance, theta)-np.einsum(
        'bi,bi->b', theta, tasks.query_cross)+.5*tasks.query_square


def _meta_loss_gradient(theta0, raw_alpha, tasks):
    """Exact second-order Meta-SGD gradient, including the learned step sizes."""
    alpha, rate_derivative = _rates(raw_alpha)
    n, p = len(tasks), len(BASIS)
    identity = np.eye(p)
    hessian = tasks.support_covariance + INNER_RIDGE*identity
    theta = np.broadcast_to(theta0, (n, p)).copy()
    jacobian_initial = np.broadcast_to(identity, (n, p, p)).copy()
    jacobian_rate = np.zeros((n, p, p))
    transition = identity-alpha[:, None]*hessian
    diagonal = np.arange(p)
    for _ in range(INNER_STEPS):
        gradient = np.einsum('bij,bj->bi', hessian, theta)-tasks.support_cross
        theta -= alpha*gradient
        jacobian_initial = transition @ jacobian_initial
        jacobian_rate = transition @ jacobian_rate
        jacobian_rate[:, diagonal, diagonal] -= gradient
    query_gradient = np.einsum('bij,bj->bi', tasks.query_covariance, theta)-tasks.query_cross
    loss = .5*np.einsum('bi,bij,bj->b', theta, tasks.query_covariance, theta)-np.einsum(
        'bi,bi->b', theta, tasks.query_cross)+.5*tasks.query_square
    grad_initial = np.einsum('bij,bi->bj', jacobian_initial, query_gradient).mean(axis=0)
    grad_rate = np.einsum('bij,bi->bj', jacobian_rate, query_gradient).mean(axis=0)*rate_derivative
    return float(loss.mean()), grad_initial, grad_rate


def _gradient_check():
    """Record a deterministic numerical check independent of research outcomes."""
    rng = np.random.default_rng(1107)
    p, n = len(BASIS), 2
    design = rng.normal(size=(n, 24, p))
    covariance = np.matmul(design.transpose(0, 2, 1), design)/24
    tasks = Tasks(covariance, rng.normal(size=(n, p))*.1,
                  covariance*.9, rng.normal(size=(n, p))*.1, np.ones(n), [{}]*n)
    parameters = rng.normal(size=2*p)*.2
    _, grad_theta, grad_rate = _meta_loss_gradient(parameters[:p], parameters[p:], tasks)
    analytic = np.concatenate([grad_theta, grad_rate])
    numerical = np.zeros_like(analytic)
    for j in range(len(parameters)):
        high, low = parameters.copy(), parameters.copy()
        high[j] += 1e-6
        low[j] -= 1e-6
        numerical[j] = (_query_losses(high[:p], high[p:], tasks).mean()-
                        _query_losses(low[:p], low[p:], tasks).mean())/2e-6
    error = float(np.max(np.abs(analytic-numerical)))
    if error > 1e-7:
        raise AssertionError(f'Meta-SGD exact gradient check failed: {error}')
    return dict(method='central finite differences', epsilon=1e-6,
                coordinates_checked=2*p, maximum_absolute_error=error,
                tolerance=1e-7, passed=True, research_outcomes_used=False)


def _combine(train, validation, factors):
    if train.market != validation.market:
        raise ValueError('Meta-training and validation must use the same market')
    a, b = _observations(train, factors), _observations(validation, factors)
    if a.empty or b.empty or not a.date.max() < b.date.min():
        raise ValueError('Meta-SGD requires chronologically disjoint train/validation periods')
    return pd.concat([a, b], ignore_index=True), pd.concat(
        [train.outcomes, validation.outcomes], ignore_index=True), a, b


def fit(train, validation, *, factors, directions, output, seed=7):
    """Fit a shared repair initializer and rates; held-out families never select it."""
    factors, signs = _selected(factors, directions)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    observations, outcomes, training_obs, validation_obs = _combine(train, validation, factors)
    with _threads():
        _write_json(output/'gradient_check.json', _gradient_check())
        statistics = _daily_statistics(observations, outcomes, factors, signs)
        training_cutoff = training_obs.date.max().normalize()+pd.Timedelta(1, 'D')
        validation_cutoff = validation_obs.date.max().normalize()+pd.Timedelta(1, 'D')
        train_all = _tasks(statistics, factors, 'train', training_obs.date.min(), training_cutoff)
        validation_all = _tasks(statistics, factors, 'validation', validation_obs.date.min(), validation_cutoff)
        train_seen = train_all.take([i for i, r in enumerate(train_all.records) if r['family'] == 'seen'])
        val_seen = validation_all.take([i for i, r in enumerate(validation_all.records) if r['family'] == 'seen'])
        val_unseen = validation_all.take([i for i, r in enumerate(validation_all.records) if r['family'] != 'seen'])
        if not len(train_seen) or not len(val_seen):
            raise ValueError('Meta-SGD needs complete 63-support/21-query tasks in both splits')
        task_records = train_all.records+validation_all.records
        pd.DataFrame(task_records).to_csv(output/'task_intervals.csv', index=False)
        _write_json(output/'factor_families.json', dict(
            seen=[f for f in factors if f not in HELD_OUT_FACTORS],
            held_out={name: [f for f in fs if f in factors] for name, fs in HELD_OUT_FAMILIES.items()},
            factor_identity_input=False, held_out_used_for_selection=False))
        theta0 = np.zeros(len(BASIS)); theta0[0] = 1.
        probability = (.1-ALPHA_MIN)/(ALPHA_MAX-ALPHA_MIN)
        raw_alpha = np.full(len(BASIS), np.log(probability/(1-probability)))
        parameters = np.concatenate([theta0, raw_alpha])
        moment, square = np.zeros_like(parameters), np.zeros_like(parameters)
        best_parameters = parameters.copy()
        best_loss, best_update, stale = float('inf'), 0, 0
        rng = np.random.default_rng(seed)
        history = []

        def validate(update, batch_loss=None, gradient_norm=None):
            nonlocal best_loss, best_parameters, best_update, stale
            theta, raw = parameters[:len(BASIS)], parameters[len(BASIS):]
            val_loss = float(_query_losses(theta, raw, val_seen).mean())
            improved = val_loss < best_loss-MIN_IMPROVEMENT
            if improved:
                best_loss, best_parameters, best_update, stale = val_loss, parameters.copy(), update, 0
            elif update:
                stale += 1
            rates, _ = _rates(raw)
            history.append(dict(update=update, train_batch_loss=batch_loss,
                train_query_loss=float(_query_losses(theta, raw, train_seen).mean()),
                validation_query_loss=val_loss,
                heldout_validation_query_loss=(float(_query_losses(theta, raw, val_unseen).mean())
                                               if len(val_unseen) else None),
                gradient_norm=gradient_norm, rate_min=float(rates.min()),
                rate_max=float(rates.max()), checkpoint_selected=improved))

        validate(0)
        for update in range(1, MAX_UPDATES+1):
            batch = train_seen.take(rng.integers(0, len(train_seen), size=BATCH_SIZE))
            loss, grad_theta, grad_rate = _meta_loss_gradient(
                parameters[:len(BASIS)], parameters[len(BASIS):], batch)
            gradient = np.concatenate([grad_theta, grad_rate])
            gradient_norm = float(np.linalg.norm(gradient))
            if not np.isfinite(loss) or not np.isfinite(gradient).all():
                raise FloatingPointError('Nonfinite Meta-SGD training loss or exact meta-gradient')
            gradient *= min(1., GRADIENT_CLIP/max(gradient_norm, 1e-16))
            moment = .9*moment+.1*gradient
            square = .999*square+.001*gradient*gradient
            parameters -= OUTER_RATE*(moment/(1-.9**update))/(np.sqrt(square/(1-.999**update))+1e-8)
            parameters[:len(BASIS)] = np.clip(parameters[:len(BASIS)], -THETA_CLIP, THETA_CLIP)
            parameters[len(BASIS):] = np.clip(parameters[len(BASIS):], -12., 12.)
            if update % VALIDATE_EVERY == 0 or update == MAX_UPDATES:
                validate(update, loss, gradient_norm)
                if stale >= PATIENCE:
                    break
        theta0, raw_alpha = best_parameters[:len(BASIS)].copy(), best_parameters[len(BASIS):].copy()
        alpha, _ = _rates(raw_alpha)
        np.savez_compressed(output/'checkpoint.npz', theta0=theta0, raw_alpha=raw_alpha,
                            alpha=alpha, basis=np.array(BASIS), factors=np.array(factors),
                            directions=signs, seed=np.array(seed), best_update=np.array(best_update))
        pd.DataFrame(history).to_csv(output/'training_loss.csv', index=False)
        protocol = dict(method='Meta-SGD', implementation='NumPy exact second-order chain-rule gradients',
            basis=list(BASIS), basis_centering='per date, over eligible observations',
            target='next-day return cross-sectional average-tie rank, centered and scaled to [-1,1]',
            task='factor x historical month; 63 settled support dates then next 21 query dates',
            feature_names=['oriented factor', 'liquidity', 'volatility', 'sign(regime)'],
            factor_identity_input=False, support_days=SUPPORT_DAYS, query_days=QUERY_DAYS,
            inner_steps=INNER_STEPS, inner_ridge=INNER_RIDGE,
            positive_rates=dict(parameterization='bounded sigmoid', minimum=ALPHA_MIN, maximum=ALPHA_MAX),
            direction_source='caller common 2018 calibration; never refitted',
            sufficient_statistics='daily mean X^T X, X^T y, y^T y; equal date weights',
            max_updates=MAX_UPDATES, updates=update, batch_size=BATCH_SIZE, seed=seed,
            outer_optimizer='Adam beta=(0.9,0.999), eps=1e-8', outer_rate=OUTER_RATE,
            gradient_clip=GRADIENT_CLIP, initial_coordinate_clip=THETA_CLIP,
            validation_every=VALIDATE_EVERY, patience=PATIENCE, best_update=best_update,
            best_validation_loss=best_loss, cpu_threads=2, train_market=train.market,
            train_start=str(training_obs.date.min().date()), train_end=str(training_obs.date.max().date()),
            validation_start=str(validation_obs.date.min().date()), validation_end=str(validation_obs.date.max().date()),
            train_tasks=len(train_seen), validation_tasks=len(val_seen),
            heldout_validation_tasks=len(val_unseen), training_labels_checked=True,
            validation_selection='seen factors only; held-out-family loss diagnostic only',
            prediction_adaptation='each calendar month: history date < month and actual label_end < month',
            perturbation='cache parameters, never predictions; identical unperturbed history for both calls')
        _write_json(output/'protocol.json', protocol)
    return dict(method='Meta-SGD', theta0=theta0, raw_alpha=raw_alpha, alpha=alpha,
                factors=factors, directions={f: int(directions[f]) for f in factors},
                output=str(output.resolve()), protocol=protocol,
                monthly_parameters={}, adaptation_records=[], history_statistics={})


def _history_availability(history, factors):
    # The complete history can contain millions of stock-date rows.  Building
    # its settlement index needs keys/indicators only, not a copy of 41 factors.
    observations = history.observations
    required = KEYS+['eligible', 'regime', 'liquidity', 'volatility']+list(factors)
    if not set(required).issubset(observations):
        raise ValueError('Missing Meta-SGD adaptation-history observations')
    metadata = observations[KEYS+['eligible']].merge(
        history.outcomes[KEYS+['label_end', 'label_valid']], on=KEYS,
        how='left', validate='one_to_one')
    metadata['date'] = pd.to_datetime(metadata.date)
    metadata['label_end'] = pd.to_datetime(metadata.label_end)
    if metadata[['label_end', 'label_valid']].isna().any().any():
        raise ValueError('Missing history settlement metadata')
    if not (metadata.label_end > metadata.date).all():
        raise ValueError('History label_end must be strictly after observation date')
    valid = metadata.eligible & metadata.label_valid.astype(bool)
    availability = metadata.loc[valid].groupby('date').agg(
        label_end=('label_end', 'max'), count=('asset', 'size'))
    return availability[availability['count'] >= 2]


def _month_parameters(model, month, history, factors, signs):
    decision = pd.Period(month, freq='M').start_time
    market = history.market if history is not None else 'no_history'
    history_key = (market, id(history))
    key = (market, str(month), id(history), tuple(factors))
    if key in model['monthly_parameters']:
        return model['monthly_parameters'][key]
    alpha = np.asarray(model['alpha'])
    theta0 = np.asarray(model['theta0'])
    theta = np.broadcast_to(theta0, (len(factors), len(BASIS))).copy()
    selected = pd.DatetimeIndex([])
    label_end = None
    reason = 'history_not_supplied'
    if history is not None:
        if history_key not in model['history_statistics']:
            # This index contains only settlement metadata, never future targets.
            availability = _history_availability(history, factors)
            model['history_statistics'][history_key] = dict(availability=availability, days={})
        cache = model['history_statistics'][history_key]
        availability = cache['availability']
        selected = pd.DatetimeIndex(availability.index[(availability.index < decision) &
                                                      (availability.label_end < decision)])[-SUPPORT_DAYS:]
        reason = 'insufficient_settled_history'
        if len(selected) == SUPPORT_DAYS:
            missing = selected.difference(pd.DatetimeIndex(cache['days']))
            if len(missing):
                obs = _observations(history.observations.loc[
                    history.observations.date.isin(missing)], factors)
                outcomes = history.outcomes.loc[history.outcomes.date.isin(missing)].copy()
                # Target values are accessed only for dates already proven settled.
                valid = outcomes.label_valid.astype(bool)
                if not (pd.to_datetime(outcomes.loc[valid, 'label_end']) < decision).all():
                    # Ineligible rows are irrelevant; validate the actual training rows below.
                    eligibility = obs[KEYS+['eligible']].merge(outcomes, on=KEYS, validate='one_to_one')
                    used = eligibility.eligible & eligibility.label_valid.astype(bool)
                    if not (pd.to_datetime(eligibility.loc[used, 'label_end']) < decision).all():
                        raise AssertionError('Prediction adaptation attempted to use an unsettled target')
                stats = _daily_statistics(obs, outcomes, factors, signs)
                for i, date in enumerate(stats.dates):
                    cache['days'][date] = (stats.covariance[i], stats.cross[i])
            covariance = np.mean([cache['days'][d][0] for d in selected], axis=0)
            cross = np.mean([cache['days'][d][1] for d in selected], axis=0)
            theta = _adapt(theta0, alpha, covariance, cross)
            label_end = availability.loc[selected, 'label_end'].max()
            if not label_end < decision:
                raise AssertionError('Monthly support was not strictly settled')
            reason = 'adapted'
            # Keep the rolling window small; old monthly parameters remain cached.
            cache['days'] = {d: cache['days'][d] for d in selected}
    for i, factor in enumerate(factors):
        record = dict(market=market, month=str(month), factor=factor,
            decision=str(decision.date()), support_days=len(selected),
            support_start=(str(selected.min().date()) if len(selected) else None),
            support_end=(str(selected.max().date()) if len(selected) else None),
            support_label_end_max=(str(label_end.date()) if label_end is not None else None),
            strictly_settled=(bool(label_end < decision) if label_end is not None else True),
            status=reason, inner_steps=(INNER_STEPS if reason == 'adapted' else 0))
        record.update({f'theta_{name}': float(theta[i, j]) for j, name in enumerate(BASIS)})
        model['adaptation_records'].append(record)
    model['monthly_parameters'][key] = theta
    return theta


def predict(model, observations, *, factors, directions, history=None):
    """Apply monthly repairs to these observations with a fixed historical path.

    Passing jointly permuted factors changes these output scores.  It cannot
    change adaptation, which is always performed on the supplied original
    ResearchData history with actual strictly settled label_end timestamps.
    """
    factors, signs = _selected(factors, directions)
    if factors != model['factors'] or any(model['directions'][f] != directions[f] for f in factors):
        raise ValueError('Prediction factors and common directions must match the fitted model')
    if history is not None and not isinstance(history, ResearchData):
        raise TypeError('Monthly adaptation history must be ResearchData')
    frame = _observations(observations, factors)
    result = frame[KEYS].copy()
    scores = np.zeros((len(frame), len(factors)))
    months = frame.date.dt.to_period('M')
    with _threads():
        for month in sorted(months.unique()):
            parameters = _month_parameters(model, month, history, factors, signs)
            month_frame = frame.loc[months == month]
            for _, positions in month_frame.groupby('date', sort=True).groups.items():
                indices = np.asarray(list(positions), dtype=int)
                values = _basis(frame.loc[indices], factors, signs)
                scores[indices] = np.einsum('fnj,fj->nf', values, parameters)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite Meta-SGD predictions')
    result[factors] = scores
    pd.DataFrame(model['adaptation_records']).to_csv(Path(model['output'])/'adaptation_log.csv', index=False)
    return result
