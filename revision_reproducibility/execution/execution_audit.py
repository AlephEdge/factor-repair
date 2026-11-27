"""Replay native paths to audit gross ADV participation and terminal stale marks.

These are capacity/valuation accounting diagnostics, not constrained-fill replays.
All research inputs are read-only. No current web data are fetched.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(os.environ.get('QUANTALEPH_ROOT', Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'possible_dir/m6_explained'), str(ROOT/'src'), str(ROOT)]
import numpy as np
import pandas as pd
import research as r

def module(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

raw = module('revision_raw_features', ROOT/'possible_dir/b_ml_v2/raw_features.py')
METHODS = ['A','B','M6_q']

def run(market):
    began=time.monotonic();cache=r.c.OUT/'cache'/market
    frame=pd.read_parquet(cache/'frame.parquet');data=r.execution_arrays(frame)
    dates=data['dates'];assets=data['assets'];na=len(assets);nf=41
    cfg=r.c.v18.study.configuration(r.c.PLAN,market)
    ranks=np.load(cache/'ranks.npy',mmap_mode='r');tilts=np.load(cache/'tilts.npy',mmap_mode='r')
    ref=pd.read_parquet(ROOT/f'runs/m6_explained/mechanism/{market}/daily.parquet')
    ref=ref[ref.method.isin(METHODS)].set_index(['date','method']).net_return
    calendar,_=raw.calendar(r.c.PLAN,market)
    _,amount=raw.raw_close_amount(r.c.PLAN,market,assets,calendar)
    adv=amount.rolling(20,min_periods=20).mean().shift(1).reindex(dates).to_numpy()
    account=r.Account(3*nf,na,cfg)
    bounds=np.r_[0,np.flatnonzero(np.diff(data['ti']))+1,len(frame)]
    daily=[];diagnostics=[];vals={m:[] for m in METHODS};native_error=0.;identity_error=0.
    primary=dates.to_series().between('2022-07-01','2026-04-30').to_numpy()
    last=np.flatnonzero(primary)[-1];wealth=np.ones(3);terminal=[]
    for t,date in enumerate(dates):
        lo,hi=bounds[t:t+2];ids=np.flatnonzero(data['eligible'][t])
        local=np.full(na,-1,dtype=int);local[data['ai'][lo:hi]]=np.arange(hi-lo);loc=local[ids]
        assert (loc>=0).all()
        base=np.asarray(ranks[:,lo:hi])[:,loc]
        scores=np.concatenate([base,base*(1+.5*np.asarray(tilts[0,lo:hi])[loc]),
                               base*(1+.5*np.asarray(tilts[1,lo:hi])[loc])])
        ranking=r.Ranking(scores,ids,na,cfg.topk)
        before=account.holdings.copy();nav=account.cash+before.sum(axis=1)
        fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        value,_=account.step(ranking,fields)
        assert np.min(fields['mark_return']) > -1
        post=account.holdings/(1+fields['mark_return'])[None,:]
        traded=abs(post-before)/nav[:,None]
        identity_error=max(identity_error,float(abs(traded.sum(axis=1)-value[:,r.COLUMNS.index('turnover')]).max()))
        avg=value.reshape(3,nf,-1).mean(axis=1)
        for j,m in enumerate(METHODS):
            native_error=max(native_error,abs(float(avg[j,0])-float(ref.loc[(date,m)])))
        if primary[t]:
            wealth*=1+avg[:,0]
            gross=traded.reshape(3,nf,na).mean(axis=1)
            for j,m in enumerate(METHODS):
                z=gross[j];ok=(z>1e-12)&np.isfinite(adv[t])&(adv[t]>0)
                # Each sleeve has equal daily capital; sum absolute orders without netting.
                for size in [1e6,1e7,1e8]:
                    part=size*z[ok]/adv[t,ok]
                    vals[m].append((size,part,z[ok]))
                    diagnostics.append({'market':market,'method':m,'date':date,'aum_local':size,
                        'gross_trade_weight':float(z.sum()),'missing_adv_trade_weight':float(z[~ok].sum()),
                        'trade_weight_above_1pct_adv':float(z[ok][part>.01].sum()),
                        'trade_weight_above_5pct_adv':float(z[ok][part>.05].sum())})
                daily.append({'market':market,'date':date,'method':m,'net_return':avg[j,0],
                    'turnover':avg[j,r.COLUMNS.index('turnover')],
                    'stale_weight':avg[j,r.COLUMNS.index('stale_weight')]})
            if t==last:
                end=account.cash+account.holdings.sum(axis=1)
                # stale_mark also identifies a missing next-open valuation.
                stale_relative=(account.holdings[:,fields['stale_mark']].sum(axis=1)/nav).reshape(3,nf).mean(axis=1)
                end_relative=(end/nav).reshape(3,nf).mean(axis=1)
                stale_fraction=stale_relative/end_relative
                for j,m in enumerate(METHODS):
                    for haircut in [0.,.25,.5,1.]:
                        terminal.append({'market':market,'method':m,'haircut':haircut,
                            'endpoint_stale_fraction':stale_fraction[j],
                            'net_return_pct':100*(wealth[j]*(1-haircut*stale_fraction[j])-1)})
        if t%500==0:print(market,str(date.date()),round(time.monotonic()-began,1),flush=True)
    assert native_error<2e-11 and identity_error<2e-11,(native_error,identity_error)
    d=pd.DataFrame(diagnostics);summary=[]
    for (method,size),g in d.groupby(['method','aum_local']):
        parts=[v for s,v,w in vals[method] if s==size]
        weights=[w for s,v,w in vals[method] if s==size]
        p=np.concatenate(parts);w=np.concatenate(weights);ix=np.argsort(p);cdf=np.cumsum(w[ix])/w.sum()
        q95=float(p[ix][np.searchsorted(cdf,.95)])
        summary.append({'market':market,'method':method,'aum_local':size,'currency':'USD' if market in ['sp500','nasdaq100'] else 'CNY',
            'trade_weight_above_1pct_adv_pct':100*g.trade_weight_above_1pct_adv.sum()/g.gross_trade_weight.sum(),
            'trade_weight_above_5pct_adv_pct':100*g.trade_weight_above_5pct_adv.sum()/g.gross_trade_weight.sum(),
            'missing_adv_trade_pct':100*g.missing_adv_trade_weight.sum()/g.gross_trade_weight.sum(),
            'weighted_p95_participation_pct':100*q95})
    pd.DataFrame(summary).to_csv(OUT/f'capacity_{market}.csv',index=False)
    pd.DataFrame(terminal).to_csv(OUT/f'stale_{market}.csv',index=False)
    pd.DataFrame(daily).to_csv(OUT/f'native_audit_{market}.csv',index=False)
    (OUT/f'audit_{market}.json').write_text(json.dumps({'market':market,'native_daily_max_error':native_error,
        'trade_reconstruction_max_error':identity_error,'sessions':int(primary.sum()),
        'scope':'gross executed native dollar-trade footprint, no cross-sleeve netting; ADV uses previous20sessions',
        'limitations':'No opening-auction volumes, impact, participation-limited fills, or actual delisting recoveries are supplied.'},indent=2))
    print(market,'COMPLETE',round(time.monotonic()-began,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--markets',nargs='+',default=['sp500','nasdaq100','csi300','star50','sse50','csi1000'])
    for market in p.parse_args().markets:run(market)
