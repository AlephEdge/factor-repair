#!/usr/bin/env python3
"""Follow-up2x2 B shape/contrast audit,added after the first pilot revealed a strength effect.

This is explanatory follow-up,not part of the prespecified48primary statistical contrasts.
Keep native B's choices and compare multiplier endpoints1/1.5 versus1/3,under binary or
continuous stock mapping. B_cont's[0.5,1.5] is rank-equivalent to[1,3]. No tuning grid.
"""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import mechanism_replay as m

METHODS=['B','B_strong_binary','B_ramp','B_cont']
OUT=m.OUT/'strength_check'


def run(market):
    began=time.monotonic();dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
    cache=m.r.c.OUT/'cache'/market;meta=json.loads((cache/'manifest.json').read_text())
    sources={str(p.relative_to(m.ROOT)):m.r.c.sha(p) for p in [Path(__file__),cache/'manifest.json',
        cache/'frame.parquet',cache/'ranks.npy',cache/'tilts.npy',m.r.c.HERE/'research_engine.py',
        m.OUT/market/'policies.parquet',m.OUT/market/'daily.parquet',m.OUT/market/'manifest.json']}
    manifest=dest/'manifest.json'
    if manifest.exists():
        prev=json.loads(manifest.read_text())
        if prev['sources']==sources and all(m.r.c.sha(dest/k)==v for k,v in prev['outputs'].items()):return
    for name in ['frame.parquet','ranks.npy','tilts.npy']:assert m.r.c.sha(cache/name)==meta['outputs'][name]
    frame=pd.read_parquet(cache/'frame.parquet');data=m.r.execution_arrays(frame);dates=data['dates'];na=len(data['assets'])
    ranks=np.load(cache/'ranks.npy',mmap_mode='r');native=np.load(cache/'tilts.npy',mmap_mode='r')
    style,_=m.r.c.v18.load_style(frame,market)
    p=pd.read_parquet(m.OUT/market/'policies.parquet');pol=p[p.method=='B_cont'].set_index('date')[m.DIMS].loc[dates].to_numpy()
    ref=pd.read_parquet(m.OUT/market/'daily.parquet').pivot(index='date',columns='method',values='net_return')
    cfg=m.r.c.v18.study.configuration(m.r.c.PLAN,market);nf=len(meta['factor_names'])
    account=m.r.Account(len(METHODS)*nf,na,cfg);records=[];err=0.;maxexit=0
    bounds=np.r_[np.flatnonzero(np.r_[True,data['ti'][1:]!=data['ti'][:-1]]),len(frame)]
    for t,date in enumerate(dates):
        lo,hi=bounds[t:t+2];eligible=np.flatnonzero(data['eligible'][t]);lookup={int(a):i for i,a in enumerate(data['ai'][lo:hi])}
        local=np.array([lookup[int(a)] for a in eligible]);base=np.asarray(ranks[:,lo:hi])[:,local]
        gb=np.asarray(native[0,lo:hi])[local];g=style[lo:hi][local]@pol[t]
        ramp=(.5*(abs(pol[t]).sum()+g)).astype(np.float32).astype(float)
        g=g.astype(np.float32).astype(float)
        score=np.concatenate([base*(1+.5*gb),base*(1+2*gb),base*(1+.5*ramp),base*(1+.5*g)])
        ranking=m.r.Ranking(score,eligible,na,cfg.topk)
        fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        values,planned=account.step(ranking,fields);maxexit=max(maxexit,int(planned.max()-cfg.n_drop))
        values=values.reshape(len(METHODS),nf,len(m.r.COLUMNS));means=values.mean(axis=1)
        for j,method in enumerate(METHODS):
            if method!='B_strong_binary':err=max(err,abs(means[j,0]-ref.loc[date,method]))
            records.append({'date':date,'method':method,**dict(zip(m.r.COLUMNS,means[j]))})
    assert err<2e-11 and maxexit==0,(market,err,maxexit)
    pd.DataFrame(records).to_parquet(dest/'daily.parquet',index=False)
    manifest.write_text(json.dumps({'sources':sources,'outputs':{'daily.parquet':m.r.c.sha(dest/'daily.parquet')},
        'baseline_error':err,'max_exit_excess':maxexit,'methods':METHODS,'status':'complete',
        'design':'Follow-up B2x2;binary weak=1+0.5*mask,binary strong=1+2*mask,ramp weak=1.25+0.25*signedrank,continuous strong=1+0.5*signedrank. Same native choices and cap10.',
        'seconds':time.monotonic()-began},indent=2)+'\n')
    print(market,'strength check complete',f'{time.monotonic()-began:.0f}s','baseline',err,flush=True)


if __name__=='__main__':
    for market in m.P['markets']:run(market)
