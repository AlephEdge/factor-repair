#!/usr/bin/env python3
"""Explanatory follow-up:normalize ONLY the20-day pair to fixed L1=1.

Matched-G controls borrow total strength from six signals. This independent follow-up
uses only liq20/vol20 weights and stock ranks;zero evidence gives no repair. The single
fixed-strength setting is specified before this follow-up's outcomes,not a tuned grid.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import mechanism_replay as m

OUT=m.OUT/'m2_strength';METHODS=['M2_q','M6_q','M2_full']


def run(market):
    started=time.monotonic();dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
    cache=m.r.c.OUT/'cache'/market;meta=json.loads((cache/'manifest.json').read_text())
    sources={str(p.relative_to(m.ROOT)):m.r.c.sha(p) for p in [Path(__file__),cache/'manifest.json',
        cache/'frame.parquet',cache/'ranks.npy',cache/'tilts.npy',m.r.c.HERE/'research_engine.py',
        m.ROOT/'runs/v5_long/m6_q/weights.csv',m.OUT/market/'daily.parquet',m.OUT/market/'manifest.json']}
    mp=dest/'manifest.json'
    if mp.exists():
        old=json.loads(mp.read_text())
        if old['sources']==sources and all(m.r.c.sha(dest/k)==v for k,v in old['outputs'].items()):return
    for k in ['frame.parquet','ranks.npy','tilts.npy']:assert m.r.c.sha(cache/k)==meta['outputs'][k]
    frame=pd.read_parquet(cache/'frame.parquet');data=m.r.execution_arrays(frame);dates=data['dates'];na=len(data['assets'])
    ranks=np.load(cache/'ranks.npy',mmap_mode='r');native=np.load(cache/'tilts.npy',mmap_mode='r')
    style,_=m.r.c.v18.load_style(frame,market);style=style[:,[1,4]]
    tab=pd.read_csv(m.ROOT/'runs/v5_long/m6_q/weights.csv',usecols=['market','date','w_liq20','w_vol20'],parse_dates=['date'])
    raw=tab[tab.market==market].set_index('date')[['w_liq20','w_vol20']].loc[dates].to_numpy()
    native2=raw/np.maximum(1,abs(raw).sum(axis=1))[:,None]
    full=np.divide(raw,abs(raw).sum(axis=1)[:,None],out=np.zeros_like(raw),where=abs(raw).sum(axis=1)[:,None]>0)
    assert abs(full).sum(axis=1).max()<=1+1e-12
    ref=pd.read_parquet(m.OUT/market/'daily.parquet').pivot(index='date',columns='method',values='net_return')
    cfg=m.r.c.v18.study.configuration(m.r.c.PLAN,market);nf=len(meta['factor_names'])
    account=m.r.Account(3*nf,na,cfg);records=[];error=0.;exits=0
    bounds=np.r_[np.flatnonzero(np.r_[True,data['ti'][1:]!=data['ti'][:-1]]),len(frame)]
    for t,date in enumerate(dates):
        lo,hi=bounds[t:t+2];eligible=np.flatnonzero(data['eligible'][t]);lookup={int(a):i for i,a in enumerate(data['ai'][lo:hi])}
        local=np.array([lookup[int(a)] for a in eligible]);base=np.asarray(ranks[:,lo:hi])[:,local];x=style[lo:hi][local]
        gs=[(x@native2[t]).astype(np.float32).astype(float),np.asarray(native[1,lo:hi])[local],(x@full[t]).astype(np.float32).astype(float)]
        ranking=m.r.Ranking(np.concatenate([base*(1+.5*g) for g in gs]),eligible,na,cfg.topk)
        fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        values,planned=account.step(ranking,fields);exits=max(exits,int(planned.max()-cfg.n_drop))
        means=values.reshape(3,nf,len(m.r.COLUMNS)).mean(axis=1)
        for j,method in enumerate(METHODS):
            if method!='M2_full':error=max(error,abs(means[j,0]-ref.loc[date,method]))
            records.append({'date':date,'method':method,**dict(zip(m.r.COLUMNS,means[j]))})
    assert error<2e-11 and exits==0,(market,error,exits)
    pd.DataFrame(records).to_parquet(dest/'daily.parquet',index=False)
    mp.write_text(json.dumps({'status':'complete','sources':sources,'outputs':{'daily.parquet':m.r.c.sha(dest/'daily.parquet')},
        'baseline_error':error,'max_exit_excess':exits,'methods':METHODS,'uses_5_or_60_day_features':False,
        'new_policy':'M2_full uses only20-day weights/ranks;divide by L1 rather than max(1,L1);zero evidence->zero;lambda0.5.',
        'followup_status':'explanatory,not a prespecified primary significance contrast',
        'seconds':time.monotonic()-started},indent=2)+'\n')
    print(market,'M2 full strength COMPLETE',f'{time.monotonic()-started:.0f}s','baseline',error,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run,market) for market in m.P['markets']]
        for job in jobs:job.result()
