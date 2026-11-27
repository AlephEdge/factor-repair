"""Run native B continuously from each of the ten previously drawn M6 opening states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import END, FIELDS, MARKETS, ORIGIN, OUT, P, RESULTS, ROOT, SPEC, draw, r, sha
from factor_repair.execution import long_only_portfolio

DRAW_FILE = RESULTS/'draw.csv'
TOLERANCE = 2e-11


def fixed_starts():
    saved = pd.read_csv(DRAW_FILE,parse_dates=['date'])
    dates = pd.DatetimeIndex(saved.loc[saved.role.eq('draw'),'date']).sort_values()
    original,candidates = draw()
    assert list(dates)==[date for date in original if date!=ORIGIN]
    assert list(saved.loc[saved.role.ne('control'),'date'])==list(candidates)
    assert len(dates)==10 and dates.is_unique and saved.seed.eq(P['seed']).all()
    return dates


def independent_check(frame, ranks, tilts, cfg, dates, starts, branch):
    """Second executor, one fixed sleeve over the full life of the middle drawn cohort."""
    date = starts[(len(starts)-1)//2]
    end_mask = frame.date.le(END).to_numpy()
    base = ranks[0,:len(frame)]
    m6 = base*(1.+.5*tilts[1])
    before = frame.date.le(date).to_numpy()
    warm = long_only_portfolio(frame.loc[before],m6[before],cfg,snapshot_dates=[date])
    state = warm.attrs['pretrade_snapshots'][date]
    live = end_mask & frame.date.ge(date).to_numpy()
    b = base*(1.+.5*tilts[0])
    comparison = long_only_portfolio(frame.loc[live],b[live],cfg,initial_state=state)
    visible = dates>=date
    assert comparison.index.equals(dates[visible])
    error = float(np.max(abs(comparison.net_return.to_numpy()-branch[visible,starts.get_loc(date),0])))
    assert error<TOLERANCE
    return dict(start=str(date.date()),factor_index=0,max_daily_error=error)


def replay(job):
    market, starts = job
    dest = OUT/market
    cache = r.c.OUT/'cache'/market
    archive = ROOT/'runs/m6_explained/quarter_models'/market
    old = json.loads((dest/'audit.json').read_text())
    meta = json.loads((cache/'manifest.json').read_text())
    archive_meta = json.loads((archive/'manifest.json').read_text())
    assert meta['sources']['native_inputs']==r.c.v18.fingerprint(r.c.PLAN,market)
    paths = [SPEC,DRAW_FILE,Path(__file__),Path(__file__).with_name('experiment.py'),
             r.c.HERE/'research_engine.py',ROOT/'src/factor_repair/execution.py',
             cache/'manifest.json',archive/'manifest.json',archive/'factor_daily.parquet',dest/'accounts.npz']
    paths += [cache/k for k in ('frame.parquet','ranks.npy','tilts.npy')]
    inputs = {str(f.relative_to(ROOT)):sha(f) for f in paths}
    for f in paths:
        key = str(f.relative_to(ROOT))
        if key in old['inputs']:
            assert inputs[key]==old['inputs'][key],key
    for name in ('frame.parquet','ranks.npy','tilts.npy'):
        assert inputs[str((cache/name).relative_to(ROOT))]==meta['outputs'][name]
    assert inputs[str((dest/'accounts.npz').relative_to(ROOT))]==old['outputs']['accounts.npz']
    assert inputs[str((archive/'factor_daily.parquet').relative_to(ROOT))]==archive_meta['outputs']['factor_daily.parquet']
    result = dest/'b_nav.npz'
    manifest = dest/'b_nav_audit.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous.get('inputs')==inputs and result.exists() and previous['output_sha256']==sha(result):
            print(market,'verified cached B replay',flush=True)
            return
    print(market,'replaying B from ten M6 portfolios',flush=True)
    frame = pd.read_parquet(cache/'frame.parquet')
    assert frame.date.is_monotonic_increasing and (frame.feature_date<frame.date).all()
    marks = frame.groupby('date').label_end.agg(['min','max'])
    assert marks['min'].equals(marks['max'])
    data = r.execution_arrays(frame)
    dates = data['dates']
    names = meta['factor_names']
    nf, na = len(names),len(data['assets'])
    cfg = r.c.v18.study.configuration(r.c.PLAN,market)
    assert nf==41 and cfg.n_drop==int(np.ceil(.1*cfg.topk))
    assert (cfg.buy_cost_bps,cfg.sell_cost_bps)==(5.,15.)
    ranks = np.load(cache/'ranks.npy',mmap_mode='r')
    tilts = np.load(cache/'tilts.npy',mmap_mode='r')
    all_days = dates[dates<=END]
    days = all_days[all_days>=starts[0]]
    assert starts.isin(days).all() and days[-1]==END
    native = {name:r.Account(nf,na,cfg) for name in ('B','M6_q')}
    ref = pd.read_parquet(archive/'factor_daily.parquet',filters=[('method','in',list(native))])
    refs = {name:g.set_index('date').loc[all_days,names].to_numpy() for name,g in ref.groupby('method')}
    errors = {name:0. for name in native}
    cohort = {}
    b_net = np.full((len(days),len(starts),nf),np.nan)
    m6_net = np.empty((len(days),nf))
    bounds = np.r_[0,np.flatnonzero(np.diff(data['ti']))+1,len(frame)]
    cap_excess = 0
    start_lookup = {d:i for i,d in enumerate(starts)}
    offset = dates.get_loc(days[0])
    for t,date in enumerate(all_days):
        lo,hi = bounds[t:t+2]
        eligible = np.flatnonzero(data['eligible'][t])
        mapper = np.full(na,-1,int)
        mapper[data['ai'][lo:hi]] = np.arange(hi-lo)
        local = mapper[eligible]
        assert (local>=0).all()
        base = np.asarray(ranks[:,lo:hi])[:,local]
        orders = {name:r.Ranking(base*(1.+.5*tilts[g,lo:hi][local]),eligible,na,cfg.topk)
                  for g,name in enumerate(('B','M6_q'))}
        fields = {k:data[k][t] for k in FIELDS}
        if date in start_lookup:
            new = native['M6_q'].clone()
            assert new.state_error(native['M6_q'])==0.
            cohort[start_lookup[date]] = new
        for name,acc in native.items():
            values,planned = acc.step(orders[name],fields)
            cap_excess = max(cap_excess,int(planned.max())-cfg.n_drop)
            errors[name] = max(errors[name],float(abs(values[:,0]-refs[name][t]).max()))
            if t>=offset and name=='M6_q':
                m6_net[t-offset] = values[:,0]
        for a,acc in cohort.items():
            values,planned = acc.step(orders['B'],fields)
            cap_excess = max(cap_excess,int(planned.max())-cfg.n_drop)
            b_net[t-offset,a] = values[:,0]
    assert len(cohort)==len(starts) and cap_excess==0 and max(errors.values())<TOLERANCE,errors
    for a,d in enumerate(starts):
        assert np.isnan(b_net[days<d,a]).all() and np.isfinite(b_net[days>=d,a]).all()
    with np.load(dest/'accounts.npz') as previous:
        assert days.equals(pd.DatetimeIndex(previous['dates'])) and list(previous['factors'])==names
        np.testing.assert_array_equal(m6_net,previous['baseline'])
        np.testing.assert_array_equal(marks.loc[days,'max'].to_numpy(),previous['marks'])
    check = independent_check(frame,ranks,tilts,cfg,days,starts,b_net)
    np.savez_compressed(result, dates=days.to_numpy(), marks=marks.loc[days,'max'].to_numpy(),
                        starts=starts.to_numpy(), factors=names, b_net=b_net, m6_net=m6_net)
    manifest.write_text(json.dumps(dict(market=market,inputs=inputs,output_sha256=sha(result),
        max_native_errors=errors,prior_m6_panel_identical=True,cloned_states=len(cohort),max_excess_exits=cap_excess,
        independent_branch=check),indent=2)+'\n')
    print(market,'verified',errors,'independent B',check['max_daily_error'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    args = p.parse_args()
    starts = fixed_starts()
    # Start the longest stock-level job first.
    markets = sorted(MARKETS,key=lambda m:(r.c.OUT/'cache'/m/'ranks.npy').stat().st_size,reverse=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(replay,[(m,starts) for m in markets]))
