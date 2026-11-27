#!/usr/bin/env python3
"""Fixed A-relative M6 experiment; executable-account returns, not shadow proxies."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import research as r

HERE = Path(__file__).resolve().parent
ROOT = r.ROOT
P = json.loads((HERE/'a_relative_protocol.json').read_text())
OUT = ROOT/'runs/m6_explained/a_relative'
METHODS = P['methods']
DIMS = r.DIMS


def policies_from_shadows(wide):
    """All signals at row t only use shadow returns through row t-2."""
    high = pd.DataFrame({k: wide[k+'_high']-wide.original for k in DIMS})
    low = pd.DataFrame({k: wide[k+'_low']-wide.original for k in DIMS})
    spread = pd.DataFrame({k: wide[k+'_high']-wide[k+'_low'] for k in DIMS})
    mh, sh, _ = r.daily_signal(high)
    ml, sl, _ = r.daily_signal(low)
    mn, sn, wn = r.daily_signal(spread)
    h, l = mh.to_numpy(), ml.to_numpy()
    direction = np.where(h>l, 1., np.where(l>h, -1., 0.))
    best = np.maximum(h, l)
    scale = np.where(direction>0, sh.to_numpy(), sl.to_numpy())
    strength = np.divide(np.maximum(best, 0.), scale, out=np.zeros_like(best),
                         where=np.isfinite(best)&np.isfinite(scale)&(scale>0))
    wa = direction*np.clip(strength, 0., 1.)
    wnq = r.hold(wide.index, wn)
    waq = r.hold(wide.index, wa)
    # Mask effective native weights WITHOUT redistributing closed dimensions.
    gateq = r.hold(wide.index, (best>0).astype(float))
    policies = {'M6_q':r.effective(wnq), 'M6_A_q':r.effective(waq),
                'M6_gateA_q':r.effective(wnq)*gateq}
    parts = {'high_excess':high, 'low_excess':low, 'mean_high':mh, 'mean_low':ml,
             'scale_high':sh, 'scale_low':sl, 'mean_native':mn, 'scale_native':sn,
             'raw_native_q':pd.DataFrame(wnq,index=wide.index,columns=DIMS),
             'raw_A_q':pd.DataFrame(waq,index=wide.index,columns=DIMS),
             'gate_q':pd.DataFrame(gateq,index=wide.index,columns=DIMS)}
    detail = pd.concat([v.add_prefix(k+'_') for k,v in parts.items()],axis=1)
    for key, value in policies.items():
        assert np.isfinite(value).all()
        assert abs(value).sum(axis=1).max()<=1+1e-12, key
    return policies, detail


def prepare(market, dates):
    tab = pd.read_csv(ROOT/'runs/v5_long/m6_q/weights.csv',
                      usecols=['date','market',*[f'w_{k}' for k in DIMS],*[f'base_{k}' for k in DIMS]],
                      parse_dates=['date'])
    tab = tab[tab.market==market].set_index('date').sort_index()
    shadow = pd.concat([pd.read_parquet(ROOT/f'runs/{d}/shadow/{market}.parquet')
                        for d in ['b_ml_v2','v5_long']])
    wide = shadow.pivot(index='date',columns='candidate',values='net_return').reindex(tab.index)
    required = ['original',*[k+'_'+side for k in DIMS for side in ['high','low']]]
    missing = wide[required].isna().to_numpy()
    assert np.all(missing==missing[:,[0]]), 'Unpaired missing shadow observations'
    policies,detail = policies_from_shadows(wide)
    rawerr = float(abs(detail[['raw_native_q_'+k for k in DIMS]].to_numpy()-tab[['w_'+k for k in DIMS]].to_numpy()).max())
    meanerr = float(np.nanmax(abs(detail[['mean_native_'+k for k in DIMS]].to_numpy()-tab[['base_'+k for k in DIMS]].to_numpy())))
    assert rawerr<3e-12 and meanerr<2e-16
    selected = {k:pd.DataFrame(v,index=tab.index,columns=DIMS).loc[dates] for k,v in policies.items()}
    long = pd.concat([v.rename_axis('date').reset_index().assign(method=k) for k,v in selected.items()],ignore_index=True)
    quarterly = detail.loc[dates].groupby(dates.to_period('Q')).head(1).copy()
    quarterly.insert(0,'quarter',quarterly.index.to_period('Q').astype(str))
    positions = pd.Series(np.arange(len(tab)),index=tab.index)
    quarterly.insert(1,'evidence_through',[str(tab.index[int(positions.loc[t])-2].date()) for t in quarterly.index])
    quarterly=quarterly.rename_axis('decision_date').reset_index()
    return {k:v.to_numpy() for k,v in selected.items()},long,detail,quarterly,{
        'native_raw_weight_max_error':rawerr,'native_mean_max_error':meanerr,
        'shadow_missing_sessions':int(missing[:,0].sum()),'shadow_sessions':len(wide),
        'paired_missingness_verified':True}


def paths(market):
    cache=r.c.OUT/'cache'/market
    return [Path(__file__),HERE/'a_relative_protocol.json',HERE/'research.py',
            r.c.HERE/'research_engine.py',r.c.HERE/'study_common.py',
            ROOT/'src/factor_repair/execution.py',ROOT/'configs/unified_benchmark.json',
            *[cache/k for k in ['frame.parquet','ranks.npy','tilts.npy','manifest.json']],
            ROOT/'runs/v5_long/m6_q/weights.csv',ROOT/f'runs/v5_long/m6_q/{market}/g_style.parquet',
            *[ROOT/f'runs/{d}/{kind}/{market}.parquet' for d in ['b_ml_v2','v5_long'] for kind in ['raw','shadow']],
            ROOT/f'runs/v14_adaptive_timing/consistency_{market}.parquet',
            ROOT/f'runs/v14_adaptive_timing/consistency_{market}.json',
            ROOT/f'runs/v20_repair_necessity/{market}/baseline_daily.parquet']


def run(market,resume=False):
    start=time.monotonic();dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
    sources={str(p.relative_to(ROOT)):r.c.sha(p) for p in paths(market)}
    manifest=dest/'manifest.json'
    if resume and manifest.exists():
        old=json.loads(manifest.read_text())
        if old['sources']==sources and all(r.c.sha(dest/k)==v for k,v in old['outputs'].items()):
            print(market,'verified completed',flush=True);return
    print(market,'loading verified cap10 cache',flush=True)
    cache=r.c.OUT/'cache'/market;meta=json.loads((cache/'manifest.json').read_text())
    assert meta['sources']['native_inputs']==r.c.v18.fingerprint(r.c.PLAN,market)
    for k in ['frame.parquet','ranks.npy','tilts.npy']:assert r.c.sha(cache/k)==meta['outputs'][k]
    frame=pd.read_parquet(cache/'frame.parquet');data=r.execution_arrays(frame);dates=data['dates']
    names=meta['factor_names'];nf=len(names);na=len(data['assets']);nm=len(METHODS);nt=len(dates)
    assert nf==41
    cfg=r.c.v18.study.configuration(r.c.PLAN,market);assert cfg.n_drop==int(np.ceil(.1*cfg.topk))
    ranks=np.load(cache/'ranks.npy',mmap_mode='r');native=np.load(cache/'tilts.npy',mmap_mode='r')
    style,saved=r.c.v18.load_style(frame,market);np.testing.assert_array_equal(saved,native[1])
    pol,long,signals,decisions,audit=prepare(market,dates)
    long.to_parquet(dest/'policies.parquet',index=False)
    signals.to_parquet(dest/'signals.parquet')
    decisions.to_csv(dest/'decisions.csv',index=False)
    oldpath=ROOT/f'runs/v14_adaptive_timing/consistency_{market}.parquet'
    assert json.loads(oldpath.with_suffix('.json').read_text())['output_sha256']==r.c.sha(oldpath)
    old=pd.read_parquet(oldpath)
    frefs={m:old[old.method==m].set_index('date')[names].reindex(dates).to_numpy() for m in r.BASE}
    ref=r.c.native_daily(market)
    refs={m:ref[ref.framework==m].set_index('date')[r.CHECK].reindex(dates).to_numpy() for m in r.BASE}
    assert all(np.isfinite(v).all() for v in [*frefs.values(),*refs.values()])
    net=np.empty((nt,nm,nf));daily=np.empty((nt,nm,len(r.COLUMNS)))
    account=r.Account(nm*nf,na,cfg)
    bounds=np.r_[np.flatnonzero(np.r_[True,data['ti'][1:]!=data['ti'][:-1]]),len(frame)]
    indices=[r.COLUMNS.index(k) for k in r.CHECK]
    ferr=derr=gerr=0.;exit_excess=0
    for t,date in enumerate(dates):
        lo,hi=bounds[t:t+2];eligible=np.flatnonzero(data['eligible'][t])
        lookup={int(a):i for i,a in enumerate(data['ai'][lo:hi])}
        local=np.array([lookup[int(a)] for a in eligible],int)
        base=np.asarray(ranks[:,lo:hi])[:,local];x=style[lo:hi][local]
        gm=np.asarray(native[1,lo:hi])[local]
        gerr=max(gerr,float(np.max(abs(x@pol['M6_q'][t]-gm))))
        gs={'B':np.asarray(native[0,lo:hi])[local],'M6_q':gm}
        for method in METHODS[3:]:
            gs[method]=np.asarray(x@pol[method][t],dtype=np.float32).astype(float)
        scores=np.concatenate([base if m=='A' else base*(1+.5*gs[m]) for m in METHODS])
        ranking=r.Ranking(scores,eligible,na,cfg.topk)
        fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        values,planned=account.step(ranking,fields)
        exit_excess=max(exit_excess,int(planned.max(initial=0)-cfg.n_drop))
        values=values.reshape(nm,nf,len(r.COLUMNS));means=values.mean(axis=1)
        net[t]=values[:,:,0];daily[t]=means
        for j,m in enumerate(r.BASE):
            ferr=max(ferr,float(abs(values[j,:,0]-frefs[m][t]).max()))
            derr=max(derr,float(abs(means[j,indices]-refs[m][t]).max()))
        if t%252==0:print(market,str(date.date()),f'{time.monotonic()-start:.0f}s',flush=True)
    assert ferr<2e-11 and derr<2e-11 and gerr<6e-8,(market,ferr,derr,gerr)
    assert exit_excess==0
    f=pd.DataFrame(net.reshape(-1,nf),columns=names)
    d=pd.DataFrame(daily.reshape(-1,len(r.COLUMNS)),columns=r.COLUMNS)
    for out in [f,d]:
        out.insert(0,'method',np.tile(METHODS,nt));out.insert(0,'date',np.repeat(dates,nm))
    f.to_parquet(dest/'factor_daily.parquet',index=False);d.to_parquet(dest/'daily.parquet',index=False)
    outputs={p.name:r.c.sha(p) for p in dest.iterdir() if p.suffix in ['.parquet','.csv']}
    manifest.write_text(json.dumps({'status':'complete','market':market,'sources':sources,'outputs':outputs,
        'methods':METHODS,'factor_names':names,'sessions':nt,'start':str(dates[0].date()),'end':str(dates[-1].date()),
        'topk':cfg.topk,'n_drop':cfg.n_drop,'factor_daily_max_error':ferr,'portfolio_daily_max_error':derr,
        'native_tilt_max_error':gerr,'max_exit_excess':exit_excess,'signal_audit':audit,
        'seconds':time.monotonic()-start},indent=2)+'\n')
    print(market,'COMPLETE',f'{time.monotonic()-start:.0f}s','baseline errors:',ferr,derr,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markets',nargs='+',default=P['markets'],choices=P['markets'])
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.workers==1:
        for market in args.markets:run(market,args.resume)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(run,m,args.resume) for m in args.markets]
            for f in futures:f.result()
