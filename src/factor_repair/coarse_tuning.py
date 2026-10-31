"""Finite hyperparameter experiments around the five existing repair families.

All mutations of imported numerical defaults are scoped and restored. Frozen
reference checkpoints and their source files are never overwritten.
"""
from __future__ import annotations
from contextlib import contextmanager
from importlib import import_module
from types import SimpleNamespace
import numpy as np
import pandas as pd
from .data_provider import ResearchData
from .method_comparison import subset, native_signals, score_table
from .signal_evaluation import ExecutionSettings, evaluate_signals

MODULES = {
    'payoff_calibration': 'factor_repair.methods.exploratory_c',
    'measurement_recovery': 'factor_repair.methods.measurement_recovery',
    'learned_repair': 'factor_repair.methods.refined_learned_repair',
    'decision_focused': 'factor_repair.methods.decision_focused',
}


def decision_start(date, months):
    if months not in (1, 2, 3, 6):
        raise ValueError('Update interval must divide one calendar year')
    date = pd.Timestamp(date)
    return pd.Timestamp(date.year, ((date.month-1)//months)*months+1, 1)


def execution_schedule(frame, frequency):
    """Gate trading only; preserve marks, eligibility and every valuation day."""
    if frequency not in ('daily', 'weekly', 'monthly'):
        raise ValueError('Unknown common execution frequency')
    result = frame.copy()
    if frequency == 'daily':
        return result
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(frame.date).unique()))
    periods = dates.to_period('W-SUN' if frequency == 'weekly' else 'M')
    allowed = set(pd.Series(dates).groupby(periods).first())
    active = pd.to_datetime(result.date).isin(allowed)
    result['can_buy'] = result.can_buy.astype(bool) & active
    result['can_sell'] = result.can_sell.astype(bool) & active
    return result


def recent_training(data, months):
    end = pd.Timestamp(data.observations.date.max())
    # DateOffset from the next day preserves a complete final calendar month.
    start = (end+pd.Timedelta(days=1))-pd.DateOffset(months=int(months))
    return subset(data, max(start, data.observations.date.min()), end)


@contextmanager
def configured(method, parameters):
    """Use candidate defaults only during a single sequential fit/prediction."""
    module = import_module(MODULES[method])
    p = parameters
    changes = {}
    if method == 'payoff_calibration':
        original_basis, original_fit = module._basis, module._fit_shapes
        def basis(a):
            values = original_basis(a)
            values[:, max(0, int(p['degree'])-1):] = 0.
            return values
        def fit_shapes(data, cutoff, factors, directions):
            begin = pd.Timestamp(cutoff)-pd.DateOffset(months=int(p['lookback_months']))
            local = subset(data, max(begin, data.observations.date.min()), pd.Timestamp(cutoff)-pd.Timedelta(days=1))
            return original_fit(local, cutoff, factors, directions)
        changes = dict(_basis=basis, _fit_shapes=fit_shapes, RIDGE=p['ridge'],
            SHAPE_FLOOR=p['shape_floor'], PENALTY=p['penalty'],
            AMPLITUDES=(0., p['max_amplitude']/2, p['max_amplitude']))
    elif method == 'measurement_recovery':
        def network(torch, channels):
            layers = []; previous = channels
            for _ in range(int(p['depth'])):
                layers += [torch.nn.Linear(previous, int(p['width'])), torch.nn.GELU()]
                previous = int(p['width'])
            return torch.nn.Sequential(*layers, torch.nn.Linear(previous, channels))
        changes = dict(_network=network, NOISE_SIGMA=p['noise_sigma'],
            LEARNING_RATE=p['learning_rate'], BATCH_SIZE=int(p['batch_size']),
            MAX_EPOCHS=int(p['max_epochs']), PATIENCE=int(p['patience']))
    elif method == 'learned_repair':
        changes = dict(CANDIDATES=((int(p['support_days']), int(p['half_life'])),),
            OUTER_UPDATES=int(p['outer_updates']), OUTER_RATE=p['outer_rate'],
            BATCH_SIZE=int(p['batch_size']), MEAN_PENALTY=p['mean_penalty'],
            PRECISION_PENALTY=p['precision_penalty'], PRECISION_MIN=p['precision_min'],
            PRECISION_MAX=p['precision_max'], REGIME_SCALE=p['regime_scale'],
            MIN_SUPPORT=int(p['min_support']), MIN_QUERY=int(p['min_query']))
    elif method == 'decision_focused':
        original_sobol = module.qmc.Sobol
        class Sobol:
            def __init__(self, *args, **kwargs):
                self.sampler = original_sobol(*args, **kwargs)
            def random_base2(self, unused):
                values = self.sampler.random_base2(int(p['search_power']))
                return (values-.5)*p['coefficient_range']/2+.5
        def score(observations, factors, directions, theta, scale):
            z = observations[factors].to_numpy(float)*np.array([directions[f] for f in factors])
            l = observations.liquidity.to_numpy(float)[:, None]
            v = observations.volatility.to_numpy(float)[:, None]
            q = np.clip(observations.regime.to_numpy(float)/(scale*p['scale_multiplier']), -3, 3)[:, None]
            residual = theta[0]*l+theta[1]*v+theta[2]*z*l+theta[3]*z*v+theta[4]*z*q+theta[5]*l*v
            return score_table(observations, factors, z+p['amplitude']*np.tanh(residual))
        changes = dict(qmc=SimpleNamespace(Sobol=Sobol), _score=score)
    old = {key: getattr(module, key) for key in changes}
    try:
        for key, value in changes.items():
            setattr(module, key, value)
        yield module
    finally:
        for key, value in old.items():
            setattr(module, key, value)


def fit_candidate(method, parameters, train, validation, factors, directions, output, seed):
    if method == 'condition':
        return None
    local = train
    months = parameters.get('train_months', parameters.get('lookback_months', 48))
    if method != 'payoff_calibration':
        local = recent_training(train, months)
    with configured(method, parameters) as module:
        return module.fit(local, validation, factors=factors, directions=directions, output=output, seed=seed)


def condition_prediction(observations, history, parameters, factors, directions, settings, cache=None):
    """Select one of four conditions/identity using strictly settled history."""
    boost = parameters['boost']; cadence = int(parameters['update_months'])
    cache = {} if cache is None else cache
    key = (id(history), float(boost), tuple(factors))
    if key not in cache:
        full = history.observations
        candidates = ['original', 'liquidity_high', 'liquidity_low', 'volatility_high', 'volatility_low']
        parts = []
        native = native_signals(full, factors, directions)
        for candidate in candidates:
            table = native.copy()
            if candidate != 'original':
                feature, side = candidate.split('_')
                active = full[feature].gt(0) if side == 'high' else full[feature].lt(0)
                table[factors] = table[factors].to_numpy()*np.where(active, 1+boost, 1)[:, None]
            result = evaluate_signals(history.execution, {candidate: table}, settings,
                outcomes=history.outcomes, settled_through=history.provenance['actual_end'], prediction_diagnostics=False)
            parts.append(result.daily[['date', 'net_return']].assign(candidate=candidate))
        pnl = pd.concat(parts).pivot(index='date', columns='candidate', values='net_return')
        ends = history.outcomes.groupby('date').label_end.max()
        cache[key] = (pnl, ends)
    pnl, ends = cache[key]
    decision_map = {date: decision_start(date, cadence) for date in pd.to_datetime(observations.date).unique()}
    decisions = pd.to_datetime(observations.date).map(decision_map)
    multiplier = np.ones(len(observations)); records = []
    for cutoff in sorted(decisions.unique()):
        cutoff = pd.Timestamp(cutoff)
        begin = cutoff-pd.DateOffset(months=int(parameters['lookback_months']))
        eligible = ends.index[(ends.index >= begin) & (ends.index < cutoff) & (ends < cutoff)]
        evidence = pnl.loc[pnl.index.isin(eligible)]
        candidate = 'original'
        if not evidence.empty:
            # Keep the original selector's mean paired three-month gains.
            # A short lookback simply supplies one shorter evidence block.
            ages = (cutoff.year-evidence.index.year)*12+cutoff.month-evidence.index.month-1
            blocks = (1+evidence).groupby(ages//3).prod()-1
            gains = blocks.sub(blocks.original, axis=0).mean()
            if gains.max()>0:
                candidate = gains.idxmax()
        if candidate != 'original':
            feature, side = candidate.split('_')
            active = observations[feature].gt(0) if side == 'high' else observations[feature].lt(0)
            multiplier[(decisions == cutoff).to_numpy() & active.to_numpy()] = 1+boost
        records.append(dict(decision=str(cutoff.date()), evidence_start=str(evidence.index.min().date()) if len(evidence) else None,
            evidence_label_end_max=str(ends.loc[evidence.index].max().date()) if len(evidence) else None,
            days=len(evidence), candidate=candidate))
    return score_table(observations, factors, observations[factors].to_numpy()*
        np.array([directions[f] for f in factors])*multiplier[:, None]), records


def learned_prediction(module, model, parameters, observations, history, factors, directions):
    cadence = int(parameters['update_months'])
    if cadence == 1:
        result = module.predict(model, observations, factors=factors, directions=directions, history=history)
        return result, model['adaptation_records']
    factors, signs = module._selected(factors, directions)
    frame = module._observations(observations, factors)
    decision_map = {date: decision_start(date, cadence) for date in frame.date.unique()}
    decisions = frame.date.map(decision_map)
    latest = decisions.max(); metadata = module._metadata(history, latest)
    selected = pd.DatetimeIndex([])
    for cutoff in sorted(decisions.unique()):
        selected = selected.union(module._available(metadata, cutoff)[-model['support_days']:])
    statistics = module._daily_statistics(history, factors, signs, cutoff=latest, selected=selected, metadata=metadata)
    scores = np.empty((len(frame), len(factors))); records = []
    for cutoff in sorted(decisions.unique()):
        available = np.flatnonzero((statistics.dates < cutoff) & (statistics.label_ends < cutoff))[-model['support_days']:]
        theta = np.broadcast_to(model['mean'], (len(factors), len(module.BASIS))).copy()
        if len(available) >= parameters['min_support']:
            weights = module._weights(len(available), model['half_life'])
            covariance = np.einsum('d,dfij->fij', weights, statistics.covariance[available])
            cross = np.einsum('d,dfi->fi', weights, statistics.cross[available])
            theta = module._adapt(model['mean'], model['log_precision'], covariance, cross)
        records.append(dict(decision=str(pd.Timestamp(cutoff).date()), support_days=len(available),
            support_label_end_max=str(statistics.label_ends[available].max().date()) if len(available) else None))
        for _, day in frame.loc[decisions == cutoff].groupby('date', sort=True):
            scores[day.index] = np.einsum('fnp,fp->nf', module._basis(day, factors, signs), theta)
    return score_table(frame, factors, scores), records


def predict_candidate(method, model, parameters, observations, history, factors, directions, settings, cache=None):
    if method == 'condition':
        return condition_prediction(observations, history, parameters, factors, directions, settings, cache)
    with configured(method, parameters) as module:
        if method == 'learned_repair':
            return learned_prediction(module, model, parameters, observations, history, factors, directions)
        return module.predict(model, observations, factors=factors, directions=directions, history=history), []
