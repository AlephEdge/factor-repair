"""Meta-learn a stable, factor-specific adaptation rule with an exact solver.

The outer problem learns a *shared* prior mean and diagonal precision, rather
than one predictive model per named factor.  Each month, each factor solves a
recency-weighted ridge problem using only strictly settled historical labels.
All basis terms are built from that factor and contemporaneous context, without
other-factor inputs. Even-polynomial interactions can retain context variation
when the factor is constant. Prediction has no persistent cache.

The finite candidate set and optimization schedule below are fixed before
validation.  The module intentionally imports no other repair method.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from factor_repair.data_provider import FUTURE, KEYS, ResearchData
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

BASIS = ('x', 'p2', 'p3', 'x_liquidity', 'x_volatility', 'x_regime',
         'p2_liquidity', 'p2_volatility', 'x_liquidity_volatility')
CANDIDATES = ((63, 21), (63, 63), (126, 21), (126, 63))
OUTER_UPDATES = 500
BATCH_SIZE = 128
OUTER_RATE = .015
MIN_SUPPORT = 20
MIN_QUERY = 10
PRECISION_MIN = .01
PRECISION_MAX = 100.
MEAN_PENALTY = .001
PRECISION_PENALTY = .0001
REGIME_SCALE = .01


def _threads():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=2)
    except ImportError:
        return nullcontext()


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def _selected(factors, directions):
    factors = list(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError('Select distinct factors for learned ridge adaptation')
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError('Supply an explicit common +/-1 direction for every factor')
    return factors, np.asarray([directions[f] for f in factors], dtype=float)


def _observations(data, factors):
    source = data.observations if isinstance(data, ResearchData) else data
    required = KEYS + ['eligible', 'liquidity', 'volatility', 'regime'] + list(factors)
    if not source.columns.is_unique or not set(required) <= set(source):
        raise ValueError('Missing or duplicate learned-adaptation observation columns')
    if set(source) & FUTURE:
        raise ValueError('Future outcomes cannot be prediction observations')
    frame = source[required].copy().reset_index(drop=True)
    frame['date'] = pd.to_datetime(frame.date, errors='raise')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Observation keys must be nonmissing and unique')
    if not frame.eligible.isin([0, 1, False, True]).all():
        raise ValueError('Eligibility must be binary')
    frame['eligible'] = frame.eligible.astype(bool)
    if not np.isfinite(frame[list(factors) + ['liquidity', 'volatility', 'regime']].to_numpy(float)).all():
        raise ValueError('Observed factor and context values must be finite')
    return frame


def _rank(values, eligible):
    """Rank against the currently eligible cross section, preserving ties.

    Ineligible rows retain finite scores by interpolation into the eligible
    empirical CDF.  They never determine centering or any fitting objective.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    result = np.zeros_like(values)
    n = int(np.sum(eligible))
    if n < 2:
        return result
    for j in range(values.shape[1]):
        sorted_values = np.sort(values[eligible, j])
        left = np.searchsorted(sorted_values, values[:, j], side='left')
        right = np.searchsorted(sorted_values, values[:, j], side='right')
        # Average zero-based rank for ties; outside values are clipped.
        result[:, j] = np.clip(2 * ((left + right - 1) / 2) / (n - 1) - 1, -1, 1)
    return result


def _basis(day, factors, signs):
    """Factor x asset x coordinate; no factor identity or other-factor input.

    P2(0) is nonzero: its context interactions can vary for a constant factor.
    """
    eligible = day.eligible.to_numpy(bool)
    x = _rank(day[list(factors)].to_numpy(float) * signs, eligible).T
    l = _rank(day.liquidity.to_numpy(float), eligible).T
    v = _rank(day.volatility.to_numpy(float), eligible).T
    r = np.tanh(day.regime.to_numpy(float)[None, :] / REGIME_SCALE)
    # Legendre polynomials are orthogonal under a uniform rank distribution.
    first = np.sqrt(3) * x
    second = np.sqrt(5) * (3*x*x - 1) / 2
    third = np.sqrt(7) * (5*x*x*x - 3*x) / 2
    l, v = np.sqrt(3)*l, np.sqrt(3)*v
    design = np.stack((first, second, third, first*l, first*v, first*r,
                       second*l, second*v, first*l*v), axis=-1)
    if eligible.any():
        design -= design[:, eligible].mean(axis=1, keepdims=True)
    return design


@dataclass
class DailyStatistics:
    dates: pd.DatetimeIndex
    label_ends: pd.DatetimeIndex
    covariance: np.ndarray
    cross: np.ndarray
    target_square: np.ndarray


def _metadata(history, cutoff):
    """Read settlement metadata only, after removing future observation dates."""
    cutoff = pd.Timestamp(cutoff)
    observations = history.observations
    observation_mask = pd.to_datetime(observations.date) < cutoff
    past = observations.loc[observation_mask, KEYS + ['eligible']].copy()
    past['_observation_position'] = np.flatnonzero(observation_mask)
    past['date'] = pd.to_datetime(past.date)
    outcome_mask = pd.to_datetime(history.outcomes.date) < cutoff
    ends = history.outcomes.loc[outcome_mask, KEYS + ['label_end', 'label_valid']].copy()
    ends['_outcome_position'] = np.flatnonzero(outcome_mask)
    ends['date'] = pd.to_datetime(ends.date)
    ends['label_end'] = pd.to_datetime(ends.label_end)
    metadata = past.merge(ends, on=KEYS, validate='one_to_one', how='left')
    if metadata[['label_end', 'label_valid']].isna().any().any():
        raise ValueError('Historical observations need explicit settlement metadata')
    if not (metadata.label_end > metadata.date).all():
        raise ValueError('Historical labels must settle after their observation dates')
    if not metadata.eligible.isin([0, 1, False, True]).all():
        raise ValueError('Historical eligibility must be binary')
    return metadata


def _available(metadata, cutoff):
    """Conservatively require the entire eligible historical day to be settled.

    Future label validity cannot affect date selection: first check settlement
    of all eligible rows, then inspect validity for those settled dates only.
    """
    cutoff = pd.Timestamp(cutoff)
    eligible = metadata.loc[(metadata.date < cutoff) & metadata.eligible.astype(bool)]
    latest = eligible.groupby('date', sort=True).label_end.max()
    settled = latest.index[latest < cutoff]
    rows = eligible.loc[eligible.date.isin(settled)].copy()
    if not rows.label_valid.isin([0, 1, False, True]).all():
        raise ValueError('Settled label validity must be binary')
    counts = rows.loc[rows.label_valid.astype(bool)].groupby('date').size()
    dates = counts.index[counts >= 2]
    return pd.DatetimeIndex(dates).sort_values()


def _daily_statistics(history, factors, signs, *, cutoff, selected=None, metadata=None):
    """Never read a target until its entire eligible date is strictly settled."""
    cutoff = pd.Timestamp(cutoff)
    metadata = _metadata(history, cutoff) if metadata is None else metadata
    available = _available(metadata, cutoff)
    if selected is not None:
        available = available.intersection(pd.DatetimeIndex(selected))
    dates, ends, covariance, cross, squares = [], [], [], [], []
    # Work one cross section at a time: never copy the full factor history.
    relevant = metadata.loc[metadata.date.isin(available)]
    for date, day_metadata in relevant.groupby('date', sort=True):
        obs_positions = day_metadata._observation_position.to_numpy(int)
        day = _observations(history.observations.iloc[obs_positions], factors)
        valid = day_metadata.loc[day_metadata.eligible.astype(bool) &
                                 day_metadata.label_valid.astype(bool)].copy()
        if not (valid.label_end < cutoff).all():
            raise AssertionError('An unsettled target entered learned adaptation')
        # Select positions using settlement metadata before accessing targets.
        valid['target'] = history.outcomes['target'].iloc[
            valid._outcome_position.to_numpy(int)].to_numpy(float)
        if not np.isfinite(valid.target.to_numpy(float)).all():
            raise ValueError('Settled valid targets must be finite')
        day = day.merge(valid[KEYS + ['target']], on=KEYS, how='left', validate='one_to_one')
        used = day.target.notna().to_numpy()
        n = int(used.sum())
        if n < 2:
            continue
        design = _basis(day, factors, signs)[:, used]
        target = day.loc[used, 'target'].rank(method='average').to_numpy(float)
        target = target - target.mean()
        scale = float(np.sqrt(np.mean(target*target)))
        # A constant-return date supplies no ranking information.
        target = target / scale if scale > 1e-12 else target*0
        covariance.append(design.transpose(0, 2, 1) @ design / n)
        cross.append(np.einsum('fnp,n->fp', design, target) / n)
        squares.append(float(np.mean(target*target)))
        dates.append(date)
        ends.append(day_metadata.loc[day_metadata.eligible.astype(bool), 'label_end'].max())
    p, f = len(BASIS), len(factors)
    return DailyStatistics(pd.DatetimeIndex(dates), pd.DatetimeIndex(ends),
        np.asarray(covariance) if dates else np.empty((0, f, p, p)),
        np.asarray(cross) if dates else np.empty((0, f, p)), np.asarray(squares))


@dataclass
class Tasks:
    covariance: np.ndarray
    cross: np.ndarray
    query_covariance: np.ndarray
    query_cross: np.ndarray
    query_square: np.ndarray
    records: list[dict]

    def take(self, indices):
        indices = np.asarray(indices, dtype=int)
        return Tasks(self.covariance[indices], self.cross[indices],
                     self.query_covariance[indices], self.query_cross[indices],
                     self.query_square[indices], [self.records[i] for i in indices])

    def __len__(self):
        return len(self.query_square)


def _weights(n, half_life):
    weights = np.exp2((np.arange(n) - n + 1) / half_life)
    return weights / weights.sum()


def _tasks(statistics, factors, start, cutoff, support_days, half_life):
    start, cutoff = pd.Timestamp(start), pd.Timestamp(cutoff)
    cov, xy, query_cov, query_xy, square, records = [], [], [], [], [], []
    months = pd.period_range(start.to_period('M'), (cutoff-pd.Timedelta(days=1)).to_period('M'), freq='M')
    for month in months:
        decision = month.start_time
        support = np.flatnonzero((statistics.dates < decision) &
                                 (statistics.label_ends < decision))[-support_days:]
        query = np.flatnonzero((statistics.dates >= max(start, decision)) &
            (statistics.dates < min(cutoff, (month+1).start_time)) &
            (statistics.label_ends < cutoff))
        if len(support) < support_days or len(query) < MIN_QUERY:
            continue
        weights = _weights(len(support), half_life)
        support_cov = np.einsum('d,dfij->fij', weights, statistics.covariance[support])
        support_xy = np.einsum('d,dfi->fi', weights, statistics.cross[support])
        for j, factor in enumerate(factors):
            cov.append(support_cov[j]); xy.append(support_xy[j])
            query_cov.append(statistics.covariance[query, j].mean(axis=0))
            query_xy.append(statistics.cross[query, j].mean(axis=0))
            square.append(float(statistics.target_square[query].mean()))
            records.append(dict(month=str(month), factor=factor,
                decision=str(decision.date()), support_days=len(support),
                support_label_end_max=str(statistics.label_ends[support].max().date()),
                query_start=str(statistics.dates[query].min().date()),
                query_end=str(statistics.dates[query].max().date()), query_days=len(query)))
    return Tasks(np.asarray(cov), np.asarray(xy), np.asarray(query_cov),
                 np.asarray(query_xy), np.asarray(square), records)


def _adapt(mean, log_precision, covariance, cross):
    precision = np.exp(log_precision)
    hessian = np.asarray(covariance) + np.diag(precision)
    rhs = np.asarray(cross) + precision*mean
    return np.linalg.solve(hessian, rhs[..., None])[..., 0]


def _loss_gradient(mean, log_precision, tasks, *, regularize=True):
    """Differentiate the exact support optimum by implicit differentiation."""
    precision = np.exp(log_precision)
    theta = _adapt(mean, log_precision, tasks.covariance, tasks.cross)
    gradient = np.einsum('bij,bj->bi', tasks.query_covariance, theta) - tasks.query_cross
    loss = .5*np.einsum('bi,bij,bj->b', theta, tasks.query_covariance, theta) - np.einsum(
        'bi,bi->b', theta, tasks.query_cross) + .5*tasks.query_square
    adjoint = np.linalg.solve(tasks.covariance + np.diag(precision), gradient[..., None])[..., 0]
    grad_mean = np.mean(adjoint*precision, axis=0)
    grad_log_precision = np.mean(adjoint*(mean-theta)*precision, axis=0)
    objective = float(loss.mean())
    if regularize:
        anchor, initial_log_precision = _initial()
        objective += .5*MEAN_PENALTY*np.sum((mean-anchor)**2)
        objective += .5*PRECISION_PENALTY*np.sum((log_precision-initial_log_precision)**2)
        grad_mean += MEAN_PENALTY*(mean-anchor)
        grad_log_precision += PRECISION_PENALTY*(log_precision-initial_log_precision)
    return objective, grad_mean, grad_log_precision


def _initial():
    mean = np.zeros(len(BASIS)); mean[0] = .05
    log_precision = np.zeros(len(BASIS)); log_precision[0] = np.log(.1)
    return mean, log_precision


def _train(tasks, seed):
    if not len(tasks):
        raise ValueError('Insufficient complete historical meta-learning episodes')
    mean, log_precision = _initial()
    parameters = np.r_[mean, log_precision]
    moment, square = np.zeros_like(parameters), np.zeros_like(parameters)
    rng, records = np.random.default_rng(seed), []
    for update in range(1, OUTER_UPDATES+1):
        batch = tasks.take(rng.integers(len(tasks), size=min(BATCH_SIZE, len(tasks))))
        loss, grad_mean, grad_precision = _loss_gradient(
            parameters[:len(BASIS)], parameters[len(BASIS):], batch)
        gradient = np.r_[grad_mean, grad_precision]
        if not np.isfinite(gradient).all() or not np.isfinite(loss):
            raise FloatingPointError('Nonfinite exact meta-gradient')
        gradient /= max(1., float(np.linalg.norm(gradient)))
        moment = .9*moment + .1*gradient
        square = .999*square + .001*gradient*gradient
        parameters -= OUTER_RATE*(moment/(1-.9**update))/(np.sqrt(square/(1-.999**update))+1e-8)
        parameters[:len(BASIS)] = np.clip(parameters[:len(BASIS)], -.5, .5)
        parameters[len(BASIS):] = np.clip(parameters[len(BASIS):],
                                        np.log(PRECISION_MIN), np.log(PRECISION_MAX))
        if update == 1 or update % 50 == 0:
            full_loss = _loss_gradient(parameters[:len(BASIS)], parameters[len(BASIS):], tasks)[0]
            records.append(dict(update=update, train_query_objective=full_loss))
    return parameters[:len(BASIS)].copy(), parameters[len(BASIS):].copy(), records


def _new_model(mean, log_precision, support_days, half_life, factors, directions):
    return dict(method='meta_learned_ridge', mean=mean, log_precision=log_precision,
                support_days=support_days, half_life=half_life, factors=list(factors),
                directions={f: int(directions[f]) for f in factors}, adaptation_records=[])


def _predict_with_statistics(model, frame, factors, signs, statistics):
    result = frame[KEYS].copy()
    scores = np.empty((len(frame), len(factors)))
    records = []
    months = frame.date.dt.to_period('M')
    for month in sorted(months.unique()):
        decision = month.start_time
        available = np.flatnonzero((statistics.dates < decision) &
                                  (statistics.label_ends < decision))[-model['support_days']:]
        theta = np.broadcast_to(model['mean'], (len(factors), len(BASIS))).copy()
        if len(available) >= MIN_SUPPORT:
            weights = _weights(len(available), model['half_life'])
            covariance = np.einsum('d,dfij->fij', weights, statistics.covariance[available])
            cross = np.einsum('d,dfi->fi', weights, statistics.cross[available])
            theta = _adapt(model['mean'], model['log_precision'], covariance, cross)
        records.append(dict(month=str(month), decision=str(decision.date()),
            support_days=len(available), adapted=bool(len(available) >= MIN_SUPPORT),
            support_label_end_max=(str(statistics.label_ends[available].max().date()) if len(available) else None),
            strictly_settled=bool(not len(available) or (statistics.label_ends[available] < decision).all())))
        for _, day in frame.loc[months == month].groupby('date', sort=True):
            scores[day.index] = np.einsum('fnp,fp->nf', _basis(day, factors, signs), theta)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite repaired factor signals')
    result[factors] = scores
    return result, records


def predict(model, observations, *, factors, directions, history=None):
    """Preserve the caller's rows and use month-start strictly settled support.

    A full future history may be supplied.  Only selected settled support dates
    have their factor observations or target values inspected.  Repeated calls
    recompute local statistics, so changed histories cannot hit a stale cache.
    """
    factors, signs = _selected(factors, directions)
    for factor in factors:
        if factor in model['directions'] and directions[factor] != model['directions'][factor]:
            raise ValueError('Common directions cannot change after fitting')
    frame = _observations(observations, factors)
    p, f = len(BASIS), len(factors)
    statistics = DailyStatistics(pd.DatetimeIndex([]), pd.DatetimeIndex([]),
        np.empty((0, f, p, p)), np.empty((0, f, p)), np.empty(0))
    with _threads():
        if history is not None and not frame.empty:
            if not isinstance(history, ResearchData):
                raise TypeError('Adaptation history must be ResearchData')
            decisions = sorted(frame.date.dt.to_period('M').unique())
            latest = decisions[-1].start_time
            metadata = _metadata(history, latest)
            selected = pd.DatetimeIndex([])
            for month in decisions:
                days = _available(metadata, month.start_time)[-model['support_days']:]
                selected = selected.union(days)
            statistics = _daily_statistics(history, factors, signs, cutoff=latest,
                                           selected=selected, metadata=metadata)
        result, records = _predict_with_statistics(model, frame, factors, signs, statistics)
    model['adaptation_records'] = records
    return result


def _evaluation_view(data, cutoff):
    """Exclude the unsettled validation tail before evaluator target access."""
    cutoff = pd.Timestamp(cutoff)
    metadata = _metadata(data, cutoff)
    # Keep every valuation row, and remove dates as a whole.
    ends = metadata.groupby('date').label_end.max()
    dates = ends.index[ends < cutoff]
    execution = data.execution.loc[pd.to_datetime(data.execution.date).isin(dates)].copy()
    outcomes = data.outcomes.loc[pd.to_datetime(data.outcomes.date).isin(dates)].copy()
    return execution, outcomes, dates


def fit(train, validation, *, factors, directions, output, seed=7):
    """Fit four fixed episodic learners; select once on common validation NAV."""
    factors, signs = _selected(factors, directions)
    a, b = _observations(train, factors), _observations(validation, factors)
    if train.market != validation.market or a.empty or b.empty or not a.date.max() < b.date.min():
        raise ValueError('Use one market with nonempty chronological train/validation periods')
    if train.market != 'nasdaq100' or a.date.min() < pd.Timestamp('2019-01-01') or a.date.max() >= pd.Timestamp('2023-01-01'):
        raise ValueError('Development fit is restricted to Nasdaq100 2019-2022')
    if b.date.min() < pd.Timestamp('2023-01-01') or b.date.max() >= pd.Timestamp('2024-01-01'):
        raise ValueError('Development validation is restricted to 2023')
    settings = ExecutionSettings(**train.provenance['execution_settings'])
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    # Persist the finite protocol before any candidate sees validation results.
    protocol = dict(method='meta_learned_ridge', basis=list(BASIS),
        candidates=[dict(support_days=s, half_life=h) for s, h in CANDIDATES],
        outer_updates=OUTER_UPDATES, batch_size=BATCH_SIZE, outer_rate=OUTER_RATE,
        selection='maximum 2023 net_excess_total_return; candidate order breaks exact ties',
        meta_objective='equal-factor, equal-month mean next-month rank-target squared error',
        target='daily valid settled return ranks, centered and normalized to population standard deviation one',
        factor_identity_input=False, feature_inputs=['one oriented factor', 'liquidity', 'volatility', 'regime'],
        factor_preservation='each channel uses one original factor and context, without other-factor inputs; even-polynomial interactions can carry context variation for constant factors',
        recency='exponential age weights in trading-date units',
        precision_bounds=[PRECISION_MIN, PRECISION_MAX], mean_penalty=MEAN_PENALTY,
        log_precision_penalty=PRECISION_PENALTY, min_support=MIN_SUPPORT,
        prediction='monthly adaptation; date and actual label_end strictly before calendar-month start',
        train_start=str(a.date.min().date()), train_end=str(a.date.max().date()),
        validation_start=str(b.date.min().date()), validation_end=str(b.date.max().date()),
        seed=int(seed), cpu_threads=2,
        reference='https://arxiv.org/abs/1805.08136')
    _json(output/'protocol.json', protocol)
    train_cutoff = pd.Timestamp('2023-01-01')
    validation_cutoff = pd.Timestamp('2024-01-01')
    combined = ResearchData(train.market,
        pd.concat([train.observations, validation.observations], ignore_index=True),
        pd.concat([train.outcomes, validation.outcomes], ignore_index=True),
        pd.concat([train.execution, validation.execution], ignore_index=True),
        train.factors, train.features, train.provenance)
    metrics, models, histories = [], [], []
    with _threads():
        train_statistics = _daily_statistics(train, factors, signs, cutoff=train_cutoff)
        all_statistics = _daily_statistics(combined, factors, signs, cutoff=validation_cutoff)
        execution, outcomes, dates = _evaluation_view(validation, validation_cutoff)
        for index, (support_days, half_life) in enumerate(CANDIDATES):
            name = f'support{support_days}_half{half_life}'
            tasks = _tasks(train_statistics, factors, a.date.min(), train_cutoff, support_days, half_life)
            mean, log_precision, training_curve = _train(tasks, seed)
            model = _new_model(mean, log_precision, support_days, half_life, factors, directions)
            scores, records = _predict_with_statistics(model, b, factors, signs, all_statistics)
            model['adaptation_records'] = records
            result = evaluate_signals(execution, {name: scores.loc[scores.date.isin(dates)]},
                                      settings, outcomes=outcomes)
            row = result.performance.iloc[0].to_dict()
            row.update(candidate=index, support_days=support_days, half_life=half_life,
                mean_rank_ic=float(result.prediction.rank_ic.mean()),
                train_query_objective=_loss_gradient(mean, log_precision, tasks)[0],
                training_tasks=len(tasks))
            metrics.append(row); models.append(model)
            histories.extend(dict(candidate=name, **record) for record in training_curve)
            pd.DataFrame(tasks.records).to_csv(output/f'{name}_tasks.csv', index=False)
            with (output/f'{name}_model.pkl').open('wb') as handle:
                pickle.dump(model, handle)
            result.prediction.to_csv(output/f'{name}_validation_ic.csv', index=False)
        # Baseline is a diagnostic, never an extra selectable model.
        original = validation.original_signals(factors=factors, directions=directions)
        baseline = evaluate_signals(execution, {'original': original.loc[original.date.isin(dates)]},
                                    settings, outcomes=outcomes)
    summary = pd.DataFrame(metrics)
    if not np.isfinite(summary.net_excess_total_return.to_numpy(float)).all():
        raise FloatingPointError('Nonfinite validation selection criterion')
    winner = int(np.argmax(summary.net_excess_total_return.to_numpy(float)))
    selected = models[winner]
    selected['protocol'] = dict(protocol, selected_candidate=winner,
        selected_support_days=selected['support_days'], selected_half_life=selected['half_life'])
    summary['selected'] = np.arange(len(summary)) == winner
    summary.to_csv(output/'candidate_validation.csv', index=False)
    baseline.performance.to_csv(output/'original_validation.csv', index=False)
    baseline.prediction.to_csv(output/'original_validation_ic.csv', index=False)
    pd.DataFrame(histories).to_csv(output/'training_curves.csv', index=False)
    pd.DataFrame(selected['adaptation_records']).to_csv(output/'validation_adaptation.csv', index=False)
    _json(output/'selected_protocol.json', selected['protocol'])
    with (output/'selected_model.pkl').open('wb') as handle:
        pickle.dump(selected, handle)
    return selected
