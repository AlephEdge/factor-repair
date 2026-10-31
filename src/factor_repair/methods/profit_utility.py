"""Nine-coordinate per-factor scoring learned from historical economic utility.

The representation is exactly the fixed basis used by refined_learned_repair.
Fitting replaces return-rank regression and meta-learning with a differentiable
long-only soft-allocation log-return objective, including turnover costs.  The
surrogate is only a training objective: validation uses the common discrete
execution engine. Each factor owns exactly nine predictive coefficients.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from factor_repair.data_provider import FUTURE, KEYS, ResearchData

BASIS = ('x', 'p2', 'p3', 'x_liquidity', 'x_volatility', 'x_regime',
         'p2_liquidity', 'p2_volatility', 'x_liquidity_volatility')
REGIME_SCALE = .01
DEFAULTS = dict(lookback_days=252, temperature=.25, anchor_penalty=.001,
                max_iter=40, buy_cost_bps=5., sell_cost_bps=15.)


def _threads():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=2)
    except ImportError:
        return nullcontext()


def _selected(factors, directions):
    factors = list(factors)
    if not factors or len(set(factors)) != len(factors):
        raise ValueError('Select distinct factors')
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError('Supply an explicit common +/-1 direction for every factor')
    return factors, np.asarray([directions[f] for f in factors], float)


def _observations(observations, factors):
    source = observations.observations if isinstance(observations, ResearchData) else observations
    required = KEYS + ['eligible', 'liquidity', 'volatility', 'regime'] + list(factors)
    if not source.columns.is_unique or not set(required) <= set(source):
        raise ValueError('Missing or duplicate observation columns')
    if set(source) & FUTURE:
        raise ValueError('Future outcomes cannot be prediction observations')
    frame = source[required].copy().reset_index(drop=True)
    frame['date'] = pd.to_datetime(frame.date, errors='raise')
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('Observation keys must be nonmissing and unique')
    if not frame.eligible.isin([0, 1, False, True]).all():
        raise ValueError('Eligibility must be binary')
    frame['eligible'] = frame.eligible.astype(bool)
    if not np.isfinite(frame[list(factors)+['liquidity', 'volatility', 'regime']].to_numpy(float)).all():
        raise ValueError('Observed factor and context values must be finite')
    return frame


def _rank(values, eligible):
    values = np.asarray(values, float)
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
        result[:, j] = np.clip(2*((left+right-1)/2)/(n-1)-1, -1, 1)
    return result


def _basis(day, factors, signs):
    eligible = day.eligible.to_numpy(bool)
    x = _rank(day[list(factors)].to_numpy(float)*signs, eligible).T
    l = _rank(day.liquidity.to_numpy(float), eligible).T
    v = _rank(day.volatility.to_numpy(float), eligible).T
    r = np.tanh(day.regime.to_numpy(float)[None, :]/REGIME_SCALE)
    first = np.sqrt(3)*x
    second = np.sqrt(5)*(3*x*x-1)/2
    third = np.sqrt(7)*(5*x*x*x-3*x)/2
    l, v = np.sqrt(3)*l, np.sqrt(3)*v
    design = np.stack((first, second, third, first*l, first*v, first*r,
                       second*l, second*v, first*l*v), axis=-1)
    if eligible.any():
        design -= design[:, eligible].mean(axis=1, keepdims=True)
    return design


def _anchor(count):
    theta = np.zeros((count, len(BASIS)))
    theta[:, 0] = 1/np.sqrt(3)
    return theta


@dataclass
class TrainingPanel:
    design: np.ndarray  # factor x day x asset x coordinate
    target: np.ndarray  # day x asset, only strictly settled values
    eligible: np.ndarray
    dates: pd.DatetimeIndex
    label_ends: pd.DatetimeIndex


def _training_panel(history, cutoff, factors, signs, lookback_days):
    """Select settlement metadata before reading any observation or target.

    Whole eligible days must be strictly settled, then have valid labels for
    every eligible stock. Invalid settled days are omitted as a whole, rather
    than using future validity to change the historical stock universe.
    """
    if not isinstance(history, ResearchData):
        raise TypeError('History must be ResearchData')
    cutoff = pd.Timestamp(cutoff)
    obs = history.observations
    obs_past = pd.to_datetime(obs.date) < cutoff
    metadata = obs.loc[obs_past, KEYS+['eligible']].copy()
    metadata['_oi'] = np.flatnonzero(obs_past)
    outcomes = history.outcomes
    out_past = pd.to_datetime(outcomes.date) < cutoff
    ends = outcomes.loc[out_past, KEYS+['label_end', 'label_valid']].copy()
    ends['_yi'] = np.flatnonzero(out_past)
    metadata = metadata.merge(ends, on=KEYS, validate='one_to_one', how='left')
    metadata['date'] = pd.to_datetime(metadata.date)
    metadata['label_end'] = pd.to_datetime(metadata.label_end)
    if metadata[['label_end', 'label_valid']].isna().any().any():
        raise ValueError('Historical observations need explicit settlement metadata')
    if not (metadata.label_end > metadata.date).all():
        raise ValueError('Historical labels must settle after their observation date')
    if not metadata.eligible.isin([0, 1, False, True]).all():
        raise ValueError('Historical eligibility must be binary')
    eligible = metadata.loc[metadata.eligible.astype(bool)]
    latest = eligible.groupby('date', sort=True).label_end.max()
    settled = latest.index[latest < cutoff]
    known = eligible.loc[eligible.date.isin(settled)]
    if not known.label_valid.isin([0, 1, False, True]).all():
        raise ValueError('Settled label validity must be binary')
    valid_days = known.groupby('date').label_valid.all()
    counts = known.groupby('date').size()
    dates = pd.DatetimeIndex(valid_days.index[valid_days & (counts >= 2)])[-lookback_days:]
    if not len(dates):
        raise ValueError('No complete strictly settled historical training days')
    chosen = metadata.loc[metadata.date.isin(dates)]
    # Only selected, settled observations and targets are inspected below.
    frame = _observations(obs.iloc[chosen._oi.to_numpy(int)], factors)
    frame['_target'] = 0.
    used = chosen.eligible.to_numpy(bool)
    targets = outcomes['target'].iloc[chosen.loc[used, '_yi'].to_numpy(int)].to_numpy(float)
    if not np.isfinite(targets).all() or (targets < -1).any():
        raise ValueError('Settled valid returns must be finite and at least -100%')
    frame.loc[used, '_target'] = targets
    assets = pd.Index(sorted(frame.asset.unique()))
    d, n, f = len(dates), len(assets), len(factors)
    design = np.zeros((f, d, n, len(BASIS)))
    target, mask = np.zeros((d, n)), np.zeros((d, n), bool)
    for i, (_, day) in enumerate(frame.groupby('date', sort=True)):
        a = assets.get_indexer(day.asset)
        design[:, i, a] = _basis(day, factors, signs)
        target[i, a] = day._target.to_numpy(float)
        mask[i, a] = day.eligible.to_numpy(bool)
    return TrainingPanel(design, target, mask, dates, pd.DatetimeIndex(latest.reindex(dates)))


def _loss_gradient(parameters, panel, *, temperature, anchor_penalty,
                   buy_cost_bps, sell_cost_bps):
    """Exact gradient of smooth net log returns and an identity-anchor prior.

    Allocation weights use softmax; training turnover compares consecutive
    target weights, without simulating the common engine's top-k/drop rule.
    """
    f, d, _, p = panel.design.shape
    theta = np.asarray(parameters).reshape(f, p)
    scores = np.einsum('fdnp,fp->fdn', panel.design, theta)/temperature
    scores = np.where(panel.eligible[None], scores, -1e30)
    scores -= scores.max(axis=2, keepdims=True)
    weights = np.exp(scores)*panel.eligible[None]
    weights /= weights.sum(axis=2, keepdims=True)
    previous = np.concatenate([np.zeros_like(weights[:, :1]), weights[:, :-1]], axis=1)
    delta = weights-previous
    epsilon = 1e-6
    smooth_abs = np.sqrt(delta*delta+epsilon*epsilon)
    buy, sell = buy_cost_bps/10000, sell_cost_bps/10000
    costs = ((buy+sell)*.5*(smooth_abs-epsilon)+(buy-sell)*.5*delta).sum(axis=2)
    returns = np.einsum('fdn,dn->fd', weights, panel.target)-costs
    wealth = 1+returns
    if (wealth <= 0).any():
        raise FloatingPointError('Nonpositive smooth training wealth')
    scale = -1/(wealth*f*d)
    # Each target weight affects the current and the next transition cost.
    cost_derivative = (buy+sell)*.5*delta/smooth_abs+(buy-sell)*.5
    dw = scale[:, :, None]*(panel.target[None]-cost_derivative)
    dw[:, :-1] += scale[:, 1:, None]*cost_derivative[:, 1:]
    ds = weights*(dw-(dw*weights).sum(axis=2, keepdims=True))/temperature
    gradient = np.einsum('fdn,fdnp->fp', ds, panel.design)
    deviation = theta-_anchor(f)
    loss = -float(np.log(wealth).mean())+anchor_penalty*.5*float(np.sum(deviation*deviation))/f
    gradient += anchor_penalty*deviation/f
    return loss, gradient.ravel()


def fit(history, *, cutoff, factors, directions, params, output=None, seed=7):
    """Fit one fixed nine-coefficient scoring rule per named factor at cutoff."""
    del seed  # Deterministic, full-batch L-BFGS-B; no random sampling.
    factors, signs = _selected(factors, directions)
    unknown = set(params)-set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown parameters: {sorted(unknown)}')
    settings = dict(DEFAULTS, **params)
    if (type(settings['lookback_days']) is not int or settings['lookback_days'] < 2 or
            type(settings['max_iter']) is not int or settings['max_iter'] < 1 or
            settings['temperature'] <= 0 or settings['anchor_penalty'] < 0 or
            settings['buy_cost_bps'] < 0 or settings['sell_cost_bps'] < 0 or
            not np.isfinite(list(settings.values())).all()):
        raise ValueError('Invalid profit-utility settings')
    with _threads():
        panel = _training_panel(history, cutoff, factors, signs, settings['lookback_days'])
        objective = dict(temperature=settings['temperature'], anchor_penalty=settings['anchor_penalty'],
                         buy_cost_bps=settings['buy_cost_bps'], sell_cost_bps=settings['sell_cost_bps'])
        initial = _anchor(len(factors)).ravel()
        initial_loss = _loss_gradient(initial, panel, **objective)[0]
        # A positive first coordinate and a bounded departure preserve each
        # factor's scoring identity; no other factor enters its design.
        bounds = [(0.10, 1.50) if i % len(BASIS) == 0 else (-.75, .75)
                  for i in range(len(initial))]
        result = minimize(lambda theta: _loss_gradient(theta, panel, **objective),
            initial, jac=True, method='L-BFGS-B', bounds=bounds,
            options=dict(maxiter=settings['max_iter'], ftol=1e-11, gtol=1e-7, maxls=15))
    theta = result.x.reshape(len(factors), len(BASIS))
    if not np.isfinite(theta).all() or result.fun > initial_loss+1e-10:
        raise FloatingPointError('Utility fit did not improve the identity objective')
    model = dict(method='profit_utility', factors=factors, basis=list(BASIS), coefficients=theta,
        directions={f: int(directions[f]) for f in factors}, cutoff=str(pd.Timestamp(cutoff).date()),
        params=settings, protocol=dict(train_start=str(panel.dates.min().date()),
            train_end=str(panel.dates.max().date()), train_days=len(panel.dates),
            label_end_max=str(panel.label_ends.max().date()), strictly_settled=True,
            coefficients_per_factor=len(BASIS), prediction_inputs='own factor, liquidity, volatility, regime',
            objective='mean soft-allocation net log return with smooth turnover costs and identity anchor',
            initial_loss=float(initial_loss), fitted_loss=float(result.fun),
            optimizer='L-BFGS-B', iterations=int(result.nit), evaluations=int(result.nfev),
            optimizer_success=bool(result.success), optimizer_message=str(result.message)))
    if output is not None:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/'model.pkl').open('wb') as stream:
            pickle.dump(model, stream)
        (folder/'fit.json').write_text(json.dumps({k: v for k, v in model.items() if k != 'coefficients'},
                                                indent=2, allow_nan=False)+'\n')
        pd.DataFrame(theta, index=factors, columns=BASIS).rename_axis('factor').to_csv(folder/'coefficients.csv')
    return model


def predict(model, observations, *, factors, directions, history=None):
    """Apply frozen quarter coefficients; prediction never reads outcomes."""
    del history
    factors, signs = _selected(factors, directions)
    if not set(factors) <= set(model['factors']):
        raise ValueError('Cannot predict a factor absent from the fitted model')
    if any(directions[f] != model['directions'][f] for f in factors):
        raise ValueError('Common directions cannot change after fitting')
    if tuple(model['basis']) != BASIS:
        raise ValueError('Unexpected predictive basis')
    frame = _observations(observations, factors)
    theta = np.asarray(model['coefficients'])[[model['factors'].index(f) for f in factors]]
    if theta.shape != (len(factors), len(BASIS)) or not np.isfinite(theta).all():
        raise ValueError('Invalid fitted coefficients')
    scores = np.empty((len(frame), len(factors)))
    with _threads():
        for _, day in frame.groupby('date', sort=True):
            scores[day.index] = np.einsum('fnp,fp->nf', _basis(day, factors, signs), theta)
    result = frame[KEYS].copy()
    result[factors] = scores
    return result
