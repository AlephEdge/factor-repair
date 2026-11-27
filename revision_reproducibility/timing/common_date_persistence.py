"""Matched-date persistence at actual quarterly decision origins.

The same calendar origins, markets, dimensions and future horizon are retained
for every lookback. Joint circular-block resampling uses identical time indices
for all markets and dimensions. Both paired intervals and a block-resampled
future-only reference are descriptive historical diagnostics, not a holdout.
"""
from pathlib import Path
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT=Path(os.environ.get('QUANTALEPH_ROOT',Path(__file__).resolve().parents[2]))
HERE=Path(__file__).resolve().parent
MARKETS=['sp500','nasdaq100','csi300','star50','sse50','csi1000']
DIMS=['liq5','liq20','liq60','vol5','vol20','vol60']
LENGTHS=[5,21,63,126,252]
REPS=10000
SEED=20261122

def statistic(x,y):
    # x/y shape: draw x calendar-origin x market x comparison.
    xx=(x-x.mean(axis=1,keepdims=True))/np.maximum(x.std(axis=1,keepdims=True),1e-30)
    yy=(y-y.mean(axis=1,keepdims=True))/np.maximum(y.std(axis=1,keepdims=True),1e-30)
    xx=xx.reshape(len(xx),-1,xx.shape[-1]);yy=yy.reshape(len(yy),-1,yy.shape[-1])
    rx=rankdata(xx,axis=1);ry=rankdata(yy,axis=1)
    rx-=rx.mean(axis=1,keepdims=True);ry-=ry.mean(axis=1,keepdims=True)
    return (rx*ry).sum(axis=1)/np.sqrt((rx*rx).sum(axis=1)*(ry*ry).sum(axis=1))

def indices(rng,n,block,b):
    starts=rng.integers(0,n,size=(b,int(np.ceil(n/block))))
    return ((starts[:,:,None]+np.arange(block))%n).reshape(b,-1)[:,:n]

def run():
    weights=pd.read_csv(ROOT/'runs/v5_long/m6_q/weights.csv',parse_dates=['date'])
    series={};source=[]
    for market in MARKETS:
        raw=pd.concat([pd.read_parquet(ROOT/f'runs/{p}/shadow/{market}.parquet') for p in ['b_ml_v2','v5_long']])
        w=raw.pivot(index='date',columns='candidate',values='net_return')
        dates=pd.DatetimeIndex(weights.loc[weights.market==market,'date'].sort_values())
        dates=dates[(dates>=w.index.min())&(dates<=w.index.max())]
        series[market]=pd.DataFrame({k:w[k+'_high']-w[k+'_low'] for k in DIMS}).reindex(dates).fillna(0.)
        source.append({'market':market,'first':str(dates[0].date()),'last':str(dates[-1].date()),'sessions':len(dates)})
    results=[];paired_origins=[];audits=[]
    columns=[(length,dim) for length in LENGTHS for dim in DIMS]
    for freq,blocks in [('M',[3,6]),('Q',[1,2])]:
        frames={}
        for market,s in series.items():
            dates=s.index
            future=s.rolling(63).mean().shift(-62)
            p=np.concatenate([s.rolling(length).mean().shift(2).to_numpy() for length in LENGTHS],axis=1)
            f=np.tile(future.to_numpy(),(1,len(LENGTHS)))
            origins=pd.Series(np.arange(len(dates)),index=dates).groupby(dates.to_period(freq)).first()
            v=origins.to_numpy();valid=np.isfinite(p[v]).all(axis=1)&np.isfinite(f[v]).all(axis=1)
            frames[market]=(origins.index[valid],p[v[valid]],f[v[valid]],dates[v[valid]])
        common=sorted(set.intersection(*[set(a[0]) for a in frames.values()]))
        x=[];y=[]
        for market,(keys,p,f,dates) in frames.items():
            loc=keys.get_indexer(common);assert (loc>=0).all()
            x.append(p[loc]);y.append(f[loc])
            for period,date in zip(common,dates[loc]):paired_origins.append({'frequency':freq,'market':market,'period':str(period),'decision_date':str(date.date())})
        x=np.stack(x,axis=1);y=np.stack(y,axis=1)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        obs=statistic(x[None],y[None])[0];n=len(common)
        np.savez_compressed(HERE/f'common_{freq}_pairs.npz',past=x,future=y,periods=np.array(list(map(str,common))),markets=MARKETS,columns=np.array([f'{L}:{d}' for L,d in columns]))
        for block in blocks:
            rng=np.random.default_rng(SEED+block+(0 if freq=='M' else 100))
            boot=[];null=[]
            for lo in range(0,REPS,128):
                b=min(128,REPS-lo);ix=indices(rng,n,block,b)
                boot.append(statistic(x[ix],y[ix]))
                # Resample future blocks jointly across all markets/dimensions,
                # independently of the fixed past sequence. Unlike the old
                # independent-market shifts, contemporaneous dependence remains.
                iy=indices(rng,n,block,b)
                null.append(statistic(np.broadcast_to(x,(b,*x.shape)),y[iy]))
            boot=np.concatenate(boot);null=np.concatenate(null)
            np.savez_compressed(HERE/f'common_{freq}_block{block}_draws.npz',paired=boot,null=null)
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            max95=float(np.quantile(np.max(np.abs(null),axis=1),.95))
            for j,(L,dim) in enumerate(columns):
                results.append({'frequency':freq,'block_periods':block,'dim':dim,'lookback':L,'horizon':63,
                    'common_origins':n,'market_origin_pairs':n*6,'first_origin':str(common[0]),'last_origin':str(common[-1]),
                    'rho':obs[j],'paired_low':lo[j],'paired_high':hi[j],
                    'null_abs95':np.quantile(abs(null[:,j]),.95),'family30_null_abs95':max95,
                    'descriptive_null_p':(1+np.sum(abs(null[:,j])>=abs(obs[j])))/(REPS+1)})
            print(freq,'block',block,'origins',n,str(common[0]),str(common[-1]),'family30_null95',max95,flush=True)
        audits.append({'frequency':freq,'common_origins':n,'first':str(common[0]),'last':str(common[-1]),'markets':len(MARKETS)})
    pd.DataFrame(results).to_csv(HERE/'common_date_persistence.csv',index=False)
    pd.DataFrame(paired_origins).to_csv(HERE/'common_decision_dates.csv',index=False)
    (HERE/'persistence_design.json').write_text(json.dumps({'sources':source,'samples':audits,'seed':SEED,'draws_per_block':REPS,
        'normalization':'Separately standardize past and future over origins within each market, then pool market-origin pairs and compute Spearman; redo this normalization inside each draw.',
        'paired_resampling':'Joint circular moving-block bootstrap of past/future paired origins, same draws across markets and all30 comparisons.',
        'null_reference':'Future blocks resampled independently of fixed past sequence, but synchronously across all markets and dimensions; this preserves cross-sectional alignment and within-block future dependence, not all longer-run serial structure.',
        'multiplicity':'family30_null_abs95 is95th percentile of maximum absolute null correlation across5lookbacks*6dimensions, separately for each frequency/block specification; paired intervals are pointwise.',
        'interpretation':'Exploratory dependence-aware reference under a block-stationarity approximation, not exact randomization inference or out-of-sample validation. Same common dates across all lookbacks/dimensions/markets within each sampling frequency.'},indent=2)+'\n')

if __name__=='__main__':run()
