"""Three predeclared amplitudes of the original six-term decision residual."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import qmc
from factor_repair.data_provider import ResearchData
from factor_repair.execution import execution_arrays
from factor_repair.signal_evaluation import ExecutionSettings

AMPLITUDES = (.25, .5, 1.)
FIELDS = ['net_return', 'benchmark_return', 'excess_return', 'turnover', 'cost',
          'cash_weight', 'stale_weight', 'blocked_buy', 'blocked_sell']


def coefficient_candidates(seed=7):
    if seed != 7:
        raise ValueError('The coefficient library is frozen at seed 7')
    return np.vstack([np.zeros(6), qmc.Sobol(6, scramble=True, seed=7).random_base2(4)*4-2])


def _score(observations, factors, directions, theta, scale, amplitude):
    if amplitude not in AMPLITUDES:
        raise ValueError('Only the three predeclared amplitudes are allowed')
    theta = np.asarray(theta, float)
    if theta.shape != (6,) or not np.isfinite(theta).all() or scale <= 0:
        raise ValueError('Six finite shared coefficient slots and positive scale required')
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError('Explicit directions required')
    a = observations[factors].to_numpy(float)*np.asarray([directions[f] for f in factors])
    l = observations.liquidity.to_numpy(float)[:, None]
    v = observations.volatility.to_numpy(float)[:, None]
    q = np.clip(observations.regime.to_numpy(float)/scale, -3, 3)[:, None]
    residual = theta[0]*l+theta[1]*v+theta[2]*a*l+theta[3]*a*v+theta[4]*a*q+theta[5]*l*v
    score = a + amplitude*np.tanh(residual)
    return pd.concat([observations[['date','asset']].reset_index(drop=True),
                      pd.DataFrame(score.astype('float32'), columns=factors)], axis=1)


def settled_history(history, cutoff):
    cutoff = pd.Timestamp(cutoff)
    start = (cutoff.to_period('Q')-2).start_time
    settled = (pd.to_datetime(history.outcomes.label_end) < cutoff).groupby(history.outcomes.date).all()
    dates = settled[settled].index
    mask = (history.observations.date >= start) & (history.observations.date < cutoff) & history.observations.date.isin(dates)
    obs = history.observations.loc[mask].reset_index(drop=True)
    if obs.empty:
        raise ValueError('No settled two-quarter history')
    dates = obs.date.unique()
    return ResearchData(history.market, obs,
        history.outcomes[history.outcomes.date.isin(dates)].reset_index(drop=True),
        history.execution[history.execution.date.isin(dates)].reset_index(drop=True),
        dict(history.factors), dict(history.features), dict(history.provenance))


def exact_daily(frame, signals, settings):
    """Array execution of the unchanged rule, including quarter boundary dust.

    Only immutable execution arrays are cached by execution_arrays. All account
    cash, holdings, blocked orders and costs are newly computed for each call.
    """
    data = execution_arrays(frame)
    values = np.asarray(signals, float)
    naccount = values.shape[0]
    scores = np.full((naccount, *data['shape']), -np.inf)
    scores[:, data['ti'], data['ai']] = values
    scores[:, ~data['eligible']] = -np.inf
    holdings = np.zeros((naccount, data['shape'][1]))
    cash = np.ones(naccount)
    rows = []
    buy_fee, sell_fee = settings.buy_cost_bps/10000, settings.sell_cost_bps/10000
    rank_index = np.arange(data['shape'][1])[None, :]
    previous_quarter = None
    for t, date in enumerate(data['dates']):
        quarter = date.to_period('Q')
        if previous_quarter is not None and quarter != previous_quarter:
            holdings[holdings <= 1e-12] = 0
        previous_quarter = quarter
        nav = cash+holdings.sum(axis=1)
        eligible = data['eligible'][t]
        count = int(eligible.sum())
        target = np.zeros_like(holdings)
        if count >= 2:
            ranked = np.argsort(-scores[:, t], axis=1, kind='stable')
            desired = np.take_along_axis((holdings > 1e-12) & eligible, ranked, axis=1)
            worst_number = np.cumsum(desired[:, ::-1], axis=1)[:, ::-1]
            desired &= ~((worst_number <= settings.n_drop) & (rank_index >= settings.topk))
            needed = np.maximum(settings.topk-desired.sum(axis=1), 0)
            additions = (~desired) & (rank_index < count)
            desired |= additions & (np.cumsum(additions, axis=1) <= needed[:, None])
            desired &= rank_index < count
            ordered = np.zeros_like(target)
            ordered[desired] = np.broadcast_to((nav*settings.investment_fraction/settings.topk)[:, None], desired.shape)[desired]
            np.put_along_axis(target, ranked, ordered, axis=1)
            flat = np.std(scores[:,t,eligible], axis=1) < 1e-12
            target[flat] = 0
        sell = np.maximum(holdings-target, 0)
        blocked_sell = sell[:,~data['can_sell'][t]].sum(axis=1)
        sell[:,~data['can_sell'][t]] = 0
        holdings -= sell
        sold = sell.sum(axis=1)
        cash += sold*(1-sell_fee)
        buy = np.maximum(target-holdings, 0)
        blocked_buy = buy[:,~data['can_buy'][t]].sum(axis=1)
        buy[:,~data['can_buy'][t]] = 0
        requested = buy.sum(axis=1)
        active = requested != 0
        scale = np.ones(naccount)
        scale[active] = np.minimum(1., np.maximum(cash[active],0)/(requested[active]*(1+buy_fee)))
        buy *= scale[:,None]
        holdings += buy
        bought = buy.sum(axis=1)
        cash -= bought*(1+buy_fee)
        fees = sold*sell_fee+bought*buy_fee
        stale = holdings[:,data['stale_mark'][t]].sum(axis=1)/nav
        holdings *= 1+data['mark_return'][t]
        end_nav = cash+holdings.sum(axis=1)
        net = end_nav/nav-1
        benchmark = np.full(naccount, data['benchmark_return'][t])
        rows.append(np.column_stack([net, benchmark, net-benchmark,
            (sold+bought)/nav, fees/nav, cash/end_nav, stale, blocked_buy/nav, blocked_sell/nav]).mean(axis=0))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(data['dates'], name='date'), columns=FIELDS).reset_index()


def fit(history, *, cutoff, factors, directions, params, output=None, seed=7):
    if set(params) - {'amplitude'}:
        raise ValueError('Amplitude is the only outer setting')
    amplitude = float(params['amplitude'])
    if amplitude not in AMPLITUDES:
        raise ValueError('Unregistered amplitude')
    data = settled_history(history, cutoff)
    settings = ExecutionSettings(**history.provenance['execution_settings'])
    scale = max(float(np.std(data.observations.loc[data.observations.eligible,'regime'].to_numpy(float))),1e-6)
    candidates = coefficient_candidates(seed)
    rows, daily_rows = [], []
    for i, theta in enumerate(candidates):
        table = _score(data.observations,factors,directions,theta,scale,amplitude)
        daily = exact_daily(data.execution,table[factors].to_numpy(float).T,settings)
        value = float(np.log1p(daily.net_return).sum())
        row = dict(candidate=i,fit_log_return=value,**{f'theta{j}':float(t) for j,t in enumerate(theta)})
        for quarter, group in daily.groupby(daily.date.dt.to_period('Q')):
            row['log_return_'+str(quarter)] = float(np.log1p(group.net_return).sum())
        rows.append(row)
        daily['candidate'] = i
        daily_rows.append(daily)
    selected = max(range(17), key=lambda i:(rows[i]['fit_log_return'],-i))
    theta = candidates[selected]
    model = dict(theta=theta.tolist(),scale=scale,selected=selected,amplitude=amplitude,
        cutoff=str(pd.Timestamp(cutoff).date()),factors=list(factors),
        directions={f:int(directions[f]) for f in factors},seed=7,
        coefficient_slots=6,active_coefficients=int(np.count_nonzero(theta)),
        original_factor_coefficient=1,lookback_quarters=2,candidates=17,
        fitting_start=str(data.observations.date.min().date()),
        fitting_end=str(data.observations.date.max().date()),
        max_label_end=str(data.outcomes.label_end.max()),
        expression='A + amplitude*tanh(theta dot [l,v,A*l,A*v,A*q,l*v])')
    if output is not None:
        dest = Path(output); dest.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(rows).to_csv(dest/'search.csv',index=False)
        pd.concat(daily_rows).to_csv(dest/'candidate_daily.csv.gz',index=False,compression='gzip')
        (dest/'model.json').write_text(json.dumps(model,indent=2)+'\n')
    return model


def predict(model, observations, *, factors, directions, history=None):
    if list(factors) != model['factors'] or any(directions[f] != model['directions'][f] for f in factors):
        raise ValueError('Prediction factor identities/directions must match fitting')
    return _score(observations,factors,directions,model['theta'],model['scale'],model['amplitude'])
