"""Select sparse points in the frozen nine-coordinate basis by exact net wealth.

Every library point has x coefficient one and at most one other nonzero
coefficient. The original factor is always preserved. No coefficient is learned
from a label at or after the decision time. A causal prefix cache carries the exact
historical library accounts forward, including their cash and locked holdings.
"""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from factor_repair.data_provider import KEYS, ResearchData
from factor_repair.methods.refined_learned_repair import BASIS, _basis, _observations, _selected, _threads
from factor_repair.signal_evaluation import ExecutionSettings

CONFIGURATIONS = (
    dict(identity=True, support_days=126, amplitude=.5),
    dict(identity=False, support_days=126, amplitude=.5),
    dict(identity=False, support_days=252, amplitude=1.),
)
_CACHE = {}


def coefficient_library(amplitude):
    rows = [np.r_[1., np.zeros(8)]]
    for coordinate in range(1, 9):
        for sign in (-1., 1.):
            theta = rows[0].copy(); theta[coordinate] = sign*float(amplitude)
            rows.append(theta)
    return np.asarray(rows)


def _digest(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()


def _settled(history, cutoff):
    """Inspect timestamps before accessing any future observations or returns."""
    cutoff = pd.Timestamp(cutoff)
    obs = history.observations
    past = obs.loc[pd.to_datetime(obs.date) < cutoff, KEYS].copy()
    ends = history.outcomes.loc[pd.to_datetime(history.outcomes.date) < cutoff, KEYS+['label_end']].copy()
    ends['label_end'] = pd.to_datetime(ends.label_end)
    meta = past.merge(ends, on=KEYS, how='left', validate='one_to_one')
    if meta.label_end.isna().any() or not (meta.label_end > pd.to_datetime(meta.date)).all():
        raise ValueError('Every historical valuation row requires valid settlement metadata')
    # Whole valuation dates settle strictly before decision, including ineligibles.
    dates = meta.groupby('date', sort=True).label_end.max()
    dates = pd.DatetimeIndex(dates.index[dates < cutoff])
    return dates, (str(meta.loc[meta.date.isin(dates), 'label_end'].max()) if len(dates) else None)


def _simulate(days, factors, signs, library, settings, assets, state=None):
    """Vectorized exact counterpart of the unchanged long-only executor."""
    f, c, n = len(factors), len(library), len(assets)
    accounts = f*c
    holdings = np.zeros((accounts, n)) if state is None else state[0].copy()
    cash = np.ones(accounts) if state is None else state[1].copy()
    returns, dates = [], []
    buy_fee, sell_fee = settings.buy_cost_bps/10000, settings.sell_cost_bps/10000
    ai = pd.Index(assets)
    for date, day in days.groupby('date', sort=True):
        day = day.set_index('asset').reindex(ai).reset_index().rename(columns={'index':'asset'})
        if day.eligible.isna().any():
            raise ValueError('Every training date must retain full valuation asset union')
        design = _basis(day, factors, signs)
        scores = np.einsum('fnp,cp->fcn', design, library).reshape(accounts, n)
        eligible = day.eligible.to_numpy(bool)
        ea = np.flatnonzero(eligible)
        nav = cash+holdings.sum(axis=1)
        target = np.zeros_like(holdings)
        if len(ea) >= 2:
            values = scores[:, ea]
            order = np.argsort(-values, axis=1, kind='stable')
            ranks = np.empty_like(order)
            np.put_along_axis(ranks, order, np.arange(len(ea))[None, :], axis=1)
            retained = holdings[:, ea] > 1e-12
            if settings.n_drop:
                worst = np.argsort(np.where(retained, ranks, -1), axis=1, kind='stable')[:, -settings.n_drop:]
                remove = np.take_along_axis(retained, worst, axis=1) & (np.take_along_axis(ranks, worst, axis=1) >= settings.topk)
                rr, cc = np.where(remove)
                retained[rr, worst[rr, cc]] = False
            ordered_retained = np.take_along_axis(retained, order, axis=1)
            capacity = np.maximum(settings.topk-retained.sum(axis=1), 0)
            fill = (~ordered_retained) & (np.cumsum(~ordered_retained, axis=1) <= capacity[:, None])
            desired = ordered_retained | fill
            desired[np.std(values, axis=1) < 1e-12] = False
            rr, cc = np.where(desired)
            target[rr, ea[order[rr, cc]]] = nav[rr]*settings.investment_fraction/settings.topk
        sell = np.maximum(holdings-target, 0)
        sell[:, ~day.can_sell.to_numpy(bool)] = 0
        holdings -= sell
        cash += sell.sum(axis=1)*(1-sell_fee)
        buy = np.maximum(target-holdings, 0)
        buy[:, ~day.can_buy.to_numpy(bool)] = 0
        requested = buy.sum(axis=1)
        scale = np.ones(accounts)
        active = requested != 0
        scale[active] = np.minimum(1., np.maximum(cash[active], 0)/(requested[active]*(1+buy_fee)))
        buy *= scale[:, None]
        holdings += buy
        cash -= buy.sum(axis=1)*(1+buy_fee)
        holdings *= 1+day.mark_return.to_numpy(float)
        net = (cash+holdings.sum(axis=1))/nav-1
        if not np.isfinite(net).all() or (cash < -1e-9).any():
            raise FloatingPointError('Invalid exact account simulation')
        returns.append(net.reshape(f, c)); dates.append(date)
    return pd.DatetimeIndex(dates), np.asarray(returns), (holdings, cash)


def _library_returns(history, cutoff, factors, signs, params, settings):
    dates, endmax = _settled(history, cutoff)
    required = KEYS+['eligible','liquidity','volatility','regime']+factors
    obs = history.observations.loc[pd.to_datetime(history.observations.date).isin(dates), required].copy()
    exe = history.execution.loc[pd.to_datetime(history.execution.date).isin(dates), KEYS+['can_buy','can_sell','mark_return']].copy()
    # Only settled observations and realised returns are copied or hashed.
    obs['date'] = pd.to_datetime(obs.date); exe['date'] = pd.to_datetime(exe.date)
    joined = obs.merge(exe, on=KEYS, how='left', validate='one_to_one').sort_values(KEYS).reset_index(drop=True)
    assets = sorted(joined.asset.unique())
    library = coefficient_library(params['amplitude'])
    key = (history.market, tuple(factors), tuple(signs), float(params['amplitude']), tuple(asdict(settings).items()))
    old = _CACHE.get(key)
    if old is not None:
        prefix = joined.loc[joined.date <= old['last']]
        if list(assets) == old['assets'] and len(prefix) == old['rows'] and _digest(prefix) == old['digest']:
            new = joined.loc[joined.date > old['last']]
            if new.empty:
                return old['dates'], old['returns'], library, endmax
            nd, nr, state = _simulate(new, factors, signs, library, settings, assets, old['state'])
            result_dates = old['dates'].append(nd)
            result_returns = np.concatenate([old['returns'], nr])
        else:
            result_dates, result_returns, state = _simulate(joined, factors, signs, library, settings, assets)
    else:
        result_dates, result_returns, state = _simulate(joined, factors, signs, library, settings, assets)
    if len(joined):
        _CACHE[key] = dict(dates=result_dates, returns=result_returns,
            state=state, assets=assets, rows=len(joined), digest=_digest(joined), last=joined.date.max())
    return result_dates, result_returns, library, endmax


def fit(history, *, cutoff, factors, directions, params, output=None, seed=7):
    """Fit one fixed protocol using strictly earlier, fully settled execution."""
    if not isinstance(history, ResearchData):
        raise TypeError('history must be ResearchData')
    factors, signs = _selected(factors, directions)
    cutoff = pd.Timestamp(cutoff)
    if int(params['support_days']) < 1 or float(params['amplitude']) <= 0:
        raise ValueError('Positive finite library parameters required')
    settings = ExecutionSettings(**history.provenance['execution_settings'])
    theta = np.tile(np.r_[1., np.zeros(8)], (len(factors), 1))
    record = dict(cutoff=str(cutoff), strictly_settled=True, support_days=0, label_end_max=None)
    if not params.get('identity', False):
        with _threads():
            dates, values, library, endmax = _library_returns(history, cutoff, factors, signs, params, settings)
        selected = np.flatnonzero(dates < cutoff)[-int(params['support_days']):]
        if len(selected):
            # Exact paid costs, locked positions, cash and historical holdings are in values.
            wealth = np.log1p(values[selected]).sum(axis=0)
            choices = wealth.argmax(axis=1)
            theta = library[choices].copy()
            record.update(support_days=len(selected), observation_end=str(dates[selected].max()),
                support_start=str(dates[selected].min()), label_end_max=endmax,
                choices=choices.tolist(), selected_log_wealth=wealth[np.arange(len(factors)),choices].tolist())
    model = dict(method='profit_discrete', coefficients=theta, factors=factors,
        directions={f:int(directions[f]) for f in factors}, params=dict(params), cutoff=str(cutoff),
        basis=list(BASIS), capacity=dict(stored_coefficients_per_factor=9,
        nonzero_coefficients_per_factor_max=2, freely_fitted_real_parameters=0,
        finite_library_points=17, context_inputs=['liquidity','volatility','regime']), record=record)
    if output is not None:
        folder=Path(output); folder.mkdir(parents=True,exist_ok=True)
        with (folder/'model.pkl').open('wb') as handle: pickle.dump(model,handle)
        (folder/'fit.json').write_text(json.dumps({k:v for k,v in model.items() if k!='coefficients'},indent=2)+'\n')
        pd.DataFrame(theta,index=factors,columns=BASIS).to_csv(folder/'coefficients.csv')
    return model


def predict(model, observations, *, factors, directions, history=None):
    factors, signs = _selected(factors, directions)
    frame = _observations(observations, factors)
    indices=[]
    for factor in factors:
        if factor not in model['factors'] or directions[factor] != model['directions'][factor]:
            raise ValueError('Factor selection/directions must match fitted model')
        indices.append(model['factors'].index(factor))
    if not frame.empty and (frame.date < pd.Timestamp(model['cutoff'])).any():
        raise ValueError('Predictions cannot precede fit cutoff')
    theta=np.asarray(model['coefficients'])[indices]
    if theta.shape != (len(factors), len(BASIS)) or not np.isfinite(theta).all() or not np.all(theta[:, 0] == 1.):
        raise ValueError('Each factor must preserve its original x coefficient at +1')
    scores=np.empty((len(frame),len(factors)))
    with _threads():
        for _,day in frame.groupby('date',sort=True):
            scores[day.index]=np.einsum('fnp,fp->nf',_basis(day,factors,signs),theta)
    result=frame[KEYS].copy();result[factors]=scores
    return result
