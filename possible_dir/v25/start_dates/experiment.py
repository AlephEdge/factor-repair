"""Rerun four original stock portfolios from ten random opens and the prior control open."""
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'runs/v25/start_dates'
RESULTS = HERE/'results'
SPEC = HERE/'protocol.json'
P = json.loads(SPEC.read_text())
MODELS = P['models']
MARKETS = P['markets']
ORIGIN = pd.Timestamp(P['origin'])
END = pd.Timestamp(P['last_order'])
FIELDS = ('can_buy','can_sell','mark_return','stale_mark','benchmark_return')
sys.path.insert(0,str(ROOT/'possible_dir/m6_explained'))
import research as r
from quarter_models_replay import align_saved_g, model_paths


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def draw():
    calendars = []
    for market in MARKETS:
        f = r.c.OUT/'cache'/market/'frame.parquet'
        dates = pd.read_parquet(f,columns=['date']).date
        calendars.append(pd.DatetimeIndex(dates.unique()).sort_values())
    common = reduce(pd.DatetimeIndex.intersection,calendars).sort_values()
    month = pd.Period(P['draw_month'], 'M')
    candidates = common[(common.to_period('M')==month)&(common!=ORIGIN)]
    rng = np.random.Generator(np.random.PCG64(P['seed']))
    selected = pd.DatetimeIndex(np.sort(rng.choice(candidates.to_numpy(),P['draws'],replace=False)))
    assert selected.is_unique and ORIGIN in common and all(d in common for d in selected)
    return sorted([ORIGIN,*selected]),candidates


def schedules(starts, dates, next_marks):
    """Half-open intervals on local sessions; the terminal mark decides completeness."""
    records = []
    for anchor in starts:
        number = 0
        while True:
            desired = anchor+pd.DateOffset(months=3*number)
            first = dates[dates.searchsorted(desired)]
            if first>END:
                break
            following = anchor+pd.DateOffset(months=3*(number+1))
            next_open = dates[dates.searchsorted(following)] if following<=dates[-1] else pd.NaT
            last_i = dates.searchsorted(END,side='right')-1
            if pd.notna(next_open):
                last_i = min(last_i,dates.get_loc(next_open)-1)
            last = dates[last_i]
            mark = next_marks.loc[last]
            complete = bool(pd.notna(next_open) and mark==next_open)
            assert first<=last<mark and (pd.isna(next_open) or mark<=next_open)
            records.append(dict(start=anchor,number=number,scheduled=desired,first=first,last=last,
                                mark=mark,next_scheduled=following,complete=complete))
            number+=1
            if not complete or mark>END:
                break
    return pd.DataFrame(records)


def clone_native(native, assets, cfg):
    nf = len(native.cash)
    acc = r.Account((len(MODELS)-1)*nf,assets,cfg)
    acc.cash.reshape(-1,nf)[:] = native.cash
    acc.holdings.reshape(-1,nf,assets)[:] = native.holdings
    assert np.array_equal(acc.cash[:nf],native.cash) and np.array_equal(acc.holdings[-nf:],native.holdings)
    return acc


def run_market(job):
    market, starts, resume = job
    started = time.monotonic()
    dest = OUT/market
    dest.mkdir(parents=True,exist_ok=True)
    cache = r.c.OUT/'cache'/market
    meta = json.loads((cache/'manifest.json').read_text())
    assert meta['sources']['native_inputs']==r.c.v18.fingerprint(r.c.PLAN,market)
    archive_dir = ROOT/'runs/m6_explained/quarter_models'/market
    audit = json.loads((archive_dir/'manifest.json').read_text())
    archive = archive_dir/'factor_daily.parquet'
    sources = [SPEC,Path(__file__),cache/'manifest.json',archive_dir/'manifest.json',r.c.HERE/'research_engine.py',
               ROOT/'src/factor_repair/execution.py',ROOT/'possible_dir/m6_explained/quarter_models_replay.py',
               ROOT/'configs/unified_benchmark.json']
    sources += [cache/k for k in ('frame.parquet','ranks.npy','tilts.npy')]
    sources += [model_paths(model,market)[1] for model in MODELS[1:]]
    sources.append(archive)
    fingerprints = {str(p.relative_to(ROOT)):sha(p) for p in sources}
    for path in sources:
        if path.parent==cache and path.name in meta['outputs']:
            assert meta['outputs'][path.name]==fingerprints[str(path.relative_to(ROOT))]
    for model in MODELS[1:]:
        key = str(model_paths(model,market)[1].relative_to(ROOT))
        assert fingerprints[key]==audit['sources'][key]
    assert fingerprints[str(archive.relative_to(ROOT))]==audit['outputs']['factor_daily.parquet']
    manifest = dest/'audit.json'
    if resume and manifest.exists():
        previous=json.loads(manifest.read_text())
        if previous['inputs']==fingerprints and all(sha(dest/k)==v for k,v in previous['outputs'].items()):
            print(market,'verified completed replay',flush=True)
            return
    frame = pd.read_parquet(cache/'frame.parquet')
    assert (frame.feature_date<frame.date).all()
    marks = frame.groupby('date').label_end.agg(['min','max'])
    assert marks['min'].equals(marks['max'])
    data = r.execution_arrays(frame)
    dates = data['dates']
    nassets,nf = len(data['assets']),len(meta['factor_names'])
    cfg = r.c.v18.study.configuration(r.c.PLAN,market)
    assert nf==41 and cfg.n_drop==int(np.ceil(.10*cfg.topk))
    assert (cfg.buy_cost_bps,cfg.sell_cost_bps)==(5.,15.)
    calendar = schedules(starts,dates,marks['max'])
    next_roll = {}
    for row in calendar.itertuples():
        next_roll.setdefault(row.first,[]).append((starts.index(row.start),row.number))
    active_days = dates[(dates>=min(starts))&(dates<=END)]
    ranks = np.load(cache/'ranks.npy',mmap_mode='r')
    native_tilt = np.load(cache/'tilts.npy',mmap_mode='r')[1]
    tilts = [align_saved_g(frame,model_paths(k,market)[1],'g_all' if k=='FFN_q' else 'g_style') for k in MODELS[1:]]
    bounds=np.r_[0,np.flatnonzero(np.diff(data['ti']))+1,len(frame)]
    warm = r.Account(nf,nassets,cfg)
    cohorts = {}
    baseline = np.zeros((len(active_days),nf))
    panel = np.full((len(active_days),len(starts),2,len(tilts),nf),np.nan)
    cap_excess = clones = 0
    references = ['M6_q',*[k+'_from_M6_q' for k in MODELS[1:]]]
    old = pd.read_parquet(archive,filters=[('method','in',references)])
    old = {name:sub.set_index('date')[meta['factor_names']] for name,sub in old.groupby('method')}
    i_day=0
    print(market,'starting',len(starts),'initial dates',flush=True)
    for t,date in enumerate(dates):
        if date>END:
            break
        lo,hi=bounds[t:t+2]
        eligible=np.flatnonzero(data['eligible'][t])
        lookup=np.full(nassets,-1,int)
        lookup[data['ai'][lo:hi]]=np.arange(hi-lo)
        local=lookup[eligible]
        assert (local>=0).all()
        base=np.asarray(ranks[:,lo:hi])[:,local]
        rank0=r.Ranking(base*(1+.5*native_tilt[lo:hi][local]),eligible,nassets,cfg.topk)
        fields={k:data[k][t] for k in FIELDS}
        if date<active_days[0]:
            warm.step(rank0,fields)
            continue
        for a,number in next_roll.get(date,[]):
            new=clone_native(warm,nassets,cfg)
            clones+=1
            if number==0:
                cohorts[a]=[new,new]
            else:
                cohorts[a][1]=new
        values,planned=warm.step(rank0,fields)
        cap_excess=max(cap_excess,int(planned.max())-cfg.n_drop)
        baseline[i_day]=values[:,0]
        rank=r.Ranking(np.concatenate([base*(1+.5*g[lo:hi][local]) for g in tilts]),eligible,nassets,cfg.topk)
        for a,(cont,paired) in cohorts.items():
            v,names=cont.step(rank,fields)
            panel[i_day,a,0]=v[:,0].reshape(len(tilts),nf)
            cap_excess=max(cap_excess,int(names.max())-cfg.n_drop)
            if paired is cont:
                panel[i_day,a,1]=panel[i_day,a,0]
            else:
                v,names=paired.step(rank,fields)
                panel[i_day,a,1]=v[:,0].reshape(len(tilts),nf)
                cap_excess=max(cap_excess,int(names.max())-cfg.n_drop)
        i_day+=1
    assert i_day==len(active_days) and cap_excess==0 and clones==len(calendar)
    native_error=float(np.max(abs(old['M6_q'].loc[active_days].to_numpy()-baseline)))
    errors={'M6_q':native_error}
    control=starts.index(ORIGIN)
    common=active_days>=ORIGIN
    for j,name in enumerate(references[1:]):
        expected=old[name].loc[active_days[common]].to_numpy()
        errors[name]=float(np.max(abs(expected-panel[common,control,1,j])))
    assert max(errors.values())<2e-11,errors
    for a,start in enumerate(starts):
        visible=active_days>=start
        assert np.isnan(panel[~visible,a]).all() and np.isfinite(panel[visible,a]).all()
        first=calendar[(calendar.start==start)&(calendar.number==0)].iloc[0]
        initial=(active_days>=first['first'])&(active_days<=first['last'])
        np.testing.assert_array_equal(panel[initial,a,0],panel[initial,a,1])
    paths=[dest/'accounts.npz',dest/'calendar.csv']
    np.savez_compressed(paths[0],dates=active_days.to_numpy(),starts=pd.DatetimeIndex(starts).to_numpy(),
                        marks=marks.loc[active_days,'max'].to_numpy(),baseline=baseline,net=panel,
                        modes=['continuous','paired'],models=MODELS,factors=meta['factor_names'])
    calendar.to_csv(paths[1],index=False)
    manifest.write_text(json.dumps(dict(market=market,inputs=fingerprints,outputs={p.name:sha(p) for p in paths},
        reference_max_error=errors,cap=cfg.n_drop,excess_exits=cap_excess,cloned_states=clones,
        factors=nf,first=str(active_days[0].date()),last=str(active_days[-1].date()),
        final_mark=str(marks.loc[active_days[-1],'max'].date()),seconds=time.monotonic()-started),indent=2))
    print(market,'complete',round(time.monotonic()-started,1),'s',errors,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--markets',nargs='+',default=MARKETS,choices=MARKETS)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    RESULTS.mkdir(parents=True,exist_ok=True)
    starts,candidates=draw()
    rows=[dict(date=d.date(),role='control' if d==ORIGIN else 'draw' if d in starts else 'candidate',
               seed=P['seed']) for d in sorted(set(candidates)|{ORIGIN})]
    pd.DataFrame(rows).to_csv(RESULTS/'draw.csv',index=False)
    print('locked dates:',[str(d.date()) for d in starts],flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_market,[(m,starts,args.resume) for m in args.markets]))


if __name__=='__main__':
    main()
