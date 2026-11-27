#!/usr/bin/env python3
"""Cache canonical ranks and build causal, fixed-current-policy IC gates."""
import argparse
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import study_common as c
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator


def rank_ic(scores, returns):
    if scores.shape[1] < 5:
        return np.full(len(scores), np.nan)
    x, y = rankdata(scores, axis=1), rankdata(returns)
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean()
    denominator = np.sqrt((x*x).sum(axis=1)*(y*y).sum())
    return np.divide(x@y, denominator, out=np.zeros(len(scores)), where=denominator>1e-12)


def block_draws(length=63):
    cfg = c.C['line1']
    rng = np.random.default_rng(cfg['seed'])
    block, reps = cfg['bootstrap_block_sessions'], cfg['bootstrap_reps']
    starts = rng.integers(0, length, size=(reps, int(np.ceil(length/block))))
    return ((starts[:, :, None]+np.arange(block))%length).reshape(reps, -1)[:, :length]


def gate(base, delta):
    base, delta = np.asarray(base), np.asarray(delta)
    n = c.C['line1']['history_sessions']
    if len(base)!=n or not np.isfinite(base).all() or not np.isfinite(delta).all():
        return {'strength': 1., 'eligible': False, 'base_ic': np.nan, 'delta_ic': np.nan, 'delta_q80': np.nan}
    upper = float(np.quantile(delta[block_draws(n)].mean(axis=1), .8))
    strength = .5 if float(base.mean())>0 and upper<0 else 1.
    return {'strength': strength, 'eligible': True, 'base_ic': float(base.mean()),
            'delta_ic': float(delta.mean()), 'delta_q80': upper}


def make_decisions(ic, dates, ends, meta, market, factor_names):
    rows = []
    for month, month_dates in pd.Series(dates, index=dates).groupby(dates.to_period('M')):
        date = month_dates.iloc[0]
        pos = dates.get_loc(date)
        stop = max(0, pos-1)
        start = max(0, stop-c.C['line1']['history_sessions'])
        quarter = str(date.to_period('Q'))
        for fw in ['B', 'M6_q']:
            for group in [*c.C['groups'], 'ALL']:
                data = ic[(ic.quarter==quarter) & (ic.framework==fw) & (ic.group==group)].set_index('date').reindex(dates[start:stop])
                result = gate(data.base_ic.to_numpy(), data.delta_ic.to_numpy())
                known_end = ends.iloc[stop-1] if stop else pd.NaT
                if stop:
                    assert known_end < date
                rows.append({'market': market, 'framework': fw, 'month': str(month), 'date': date, 'quarter': quarter,
                             'group': group, 'policy_known_date': meta[quarter]['policy_known_date'],
                             'window_start': dates[start] if stop>start else pd.NaT,
                             'known_through': dates[stop-1] if stop else pd.NaT,
                             'known_label_end': known_end, 'observations': stop-start, **result})
    result = pd.DataFrame(rows)
    weights = {name: len(factors)/len(factor_names) for name, factors in c.C['groups'].items()}
    strength = result[result.group!='ALL'].copy()
    strength['weighted_strength'] = strength.strength*strength.group.map(weights)
    uniform = strength.groupby(['framework', 'date']).weighted_strength.sum().rename('uniform_strength').reset_index()
    training = uniform[uniform.date.between(c.C['calibration_start'], c.C['calibration_end'])]
    assert training.groupby('framework').size().eq(12).all()
    fixed = training.groupby('framework').uniform_strength.mean().to_dict()
    return result, uniform, fixed


def risk_budget(native, dates, ends):
    risk = c.C['line3']
    a = native[native.framework=='A'].set_index('date').net_return.reindex(dates)
    vol = a.ewm(halflife=risk['volatility_half_life'], min_periods=risk['minimum_history_sessions'], adjust=False).std().shift(2)*np.sqrt(252)
    raw = (risk['annual_volatility_target']/vol).clip(risk['min_exposure'], risk['max_exposure']).fillna(1.)
    week = dates.to_period('W-SUN')
    first = np.r_[True, week[1:]!=week[:-1]]
    rho = raw.where(first).ffill()
    decision = pd.Series(pd.NaT, index=dates, dtype='datetime64[ns]')
    decision.loc[first] = dates[first]
    decision = decision.ffill()
    cutoff = pd.Series(dates, index=dates).shift(2)
    label = ends.shift(2)
    frame = pd.DataFrame({'date': dates, 'rho': rho.to_numpy(), 'rho_lag5': rho.shift(5).fillna(1.).to_numpy(),
                          'volatility': vol.to_numpy(), 'rebalance_week': first, 'budget_decision_date': decision.to_numpy(),
                          'known_through': cutoff.where(first).ffill().to_numpy(),
                          'known_label_end': label.where(first).ffill().to_numpy()})
    fixed = float(frame[frame.date.between(c.C['calibration_start'], c.C['calibration_end'])].rho.mean())
    return frame, fixed


def run(market, resume=False):
    began = time.monotonic()
    dest = c.OUT/'cache'/market
    dest.mkdir(parents=True, exist_ok=True)
    key = {**c.source_fingerprint(market), 'prepare': c.sha(__file__)}
    manifest = dest/'manifest.json'
    if resume and manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous.get('status')=='complete' and previous.get('sources')==key:
            if all(c.sha(dest/name)==digest for name, digest in previous['outputs'].items()):
                print(f'{market}: completed source-matching cache', flush=True)
                return
    cfg = c.v18.study.configuration({**c.PLAN, 'daily_drop_fraction_of_holdings': c.C['execution_cap']}, market)
    assert cfg.n_drop==max(1,int(np.ceil(cfg.topk*.1)))
    names = list(cfg.factors)
    assert sorted(f for fs in c.C['groups'].values() for f in fs)==sorted(names)
    group_indices = {g: [names.index(f) for f in fs] for g, fs in c.C['groups'].items()}
    group_indices['ALL'] = list(range(len(names)))
    frame = c.v18.rp.online_frame(c.PLAN, market, cfg)
    assert (frame.feature_date<frame.date).all()
    dates = pd.DatetimeIndex(frame.date.unique())
    ends = frame.groupby('date').label_end.max().reindex(dates)
    styles, saved_g = c.v18.load_style(frame, market)
    choices = pd.read_csv(c.ROOT/f'runs/unified_six_markets/{market}/base_operations.csv').set_index('quarter')
    weights = pd.read_csv(c.ROOT/'runs/v5_long/m6_q/weights.csv', parse_dates=['date'])
    weights = weights[weights.market==market].set_index('date')
    ranks = np.lib.format.open_memmap(dest/'ranks.npy', mode='w+', dtype='float64', shape=(len(names),len(frame)))
    tilts = np.lib.format.open_memmap(dest/'tilts.npy', mode='w+', dtype='float64', shape=(2,len(frame)))
    tilts[1] = saved_g
    quarters, meta = [], {}
    for q, ix in frame.groupby(frame.date.dt.to_period('Q').astype(str)).indices.items():
        first, stop = dates.get_loc(frame.date.iloc[ix[0]]), dates.get_loc(frame.date.iloc[ix[-1]])+1
        choice = str(choices.loc[q,'candidate'])
        tilts[0,ix] = c.v18.b_tilt(frame.iloc[ix], choice)
        w = weights.loc[dates[first], c.v18.WCOLS].to_numpy(float)
        assert np.max(np.abs(weights.reindex(dates[first:stop])[c.v18.WCOLS].to_numpy()-w))<1e-12
        quarters.append({'quarter':q,'lo':max(0,first-64),'first':first,'stop':stop,'B':choice,'M6_q':w})
        meta[q] = {'policy_known_date': str(dates[first].date()), 'B': choice, 'M6_q': w.tolist()}
    ic_rows = []
    directions = c.v18.rp.frozen_directions()
    print(f'{market}: caching ranks and current-policy IC; {len(dates)} sessions', flush=True)
    for month, indices in frame.groupby(frame.date.dt.to_period('M')).indices.items():
        part = frame.iloc[indices].reset_index(drop=True)
        ev = Evaluator(Panel(part, {'part':part}, {}, {}), cfg)
        ev.set_factor_directions(directions)
        env = ev.env('part')
        values = np.array([env[f] for f in names])
        ranks[:,indices] = values
        for date, ix in part.groupby('date').indices.items():
            position = dates.get_loc(date)
            rows = part.iloc[ix]
            good = rows.eligible.to_numpy(bool) & np.isfinite(rows.mark_return.to_numpy(float))
            raw_ix = indices[ix]
            factor = values[:,ix][:,good]
            returns = rows.mark_return.to_numpy(float)[good]
            base = rank_ic(factor, returns)
            cache_b = {}
            for q in quarters:
                if not q['lo']<=position<q['stop']:
                    continue
                if q['B'] not in cache_b:
                    g = c.v18.b_tilt(rows, q['B'])[good]
                    cache_b[q['B']] = rank_ic(factor*(1+.5*g),returns)
                g = c.v18.m6_tilt(styles[raw_ix], q['M6_q'])
                if q['first']<=position<q['stop']:
                    assert np.max(abs(g-saved_g[raw_ix]))<=2e-7
                    g = saved_g[raw_ix]
                repaired = {'B':cache_b[q['B']], 'M6_q':rank_ic(factor*(1+.5*g[good]),returns)}
                for fw, after in repaired.items():
                    for group, factors in group_indices.items():
                        base_mean, delta = float(np.mean(base[factors])), float(np.mean((after-base)[factors]))
                        ic_rows.append({'date':date,'label_end':ends.loc[date], 'quarter':q['quarter'],
                                        'framework':fw,'group':group,'base_ic':base_mean,'delta_ic':delta})
        if month.month==1:
            print(f'{market}: {month}, {time.monotonic()-began:.0f}s',flush=True)
    ranks.flush(); tilts.flush()
    keep = ['date','asset','eligible','can_buy','can_sell','mark_return','stale_mark','benchmark_return','feature_date','label_end']
    frame[keep].to_parquet(dest/'frame.parquet',index=False)
    ic = pd.DataFrame(ic_rows)
    ic.to_parquet(dest/'ic.parquet',index=False)
    decisions, uniform, fixed = make_decisions(ic,dates,ends,meta,market,names)
    decisions.to_csv(dest/'decisions.csv',index=False)
    uniform.to_csv(dest/'uniform.csv',index=False)
    risk, fixed_risk = risk_budget(c.native_daily(market),dates,ends)
    risk.to_csv(dest/'risk.csv',index=False)
    outputs = ['ranks.npy','tilts.npy','frame.parquet','ic.parquet','decisions.csv','uniform.csv','risk.csv']
    manifest.write_text(json.dumps({'status':'complete','market':market,'sources':key,
                                    'outputs':{name:c.sha(dest/name) for name in outputs}, 'factor_names':names,
                                    'topk':cfg.topk,'n_drop':cfg.n_drop,'policy_metadata':meta,
                                    'fixed_strength':fixed,'fixed_exposure':fixed_risk,
                                    'rows':len(frame),'sessions':len(dates),'seconds':time.monotonic()-began},indent=2))
    print(f'{market}: CACHE COMPLETE, {time.monotonic()-began:.0f}s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--markets',nargs='+',default=c.MARKETS,choices=c.MARKETS)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    for market in args.markets:run(market,args.resume)
