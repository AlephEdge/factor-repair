#!/usr/bin/env python3
"""Prespecified M6 mechanism interventions; original files are read-only.

Run: .venv/bin/python possible_dir/m6_explained/research.py --markets sse50
Outputs: runs/m6_explained (accounts), this folder/results (human-readable audit).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'v23_rank_quality'))
import study_common as c
from research_engine import Account, Ranking, COLUMNS
from factor_repair.execution import execution_arrays

P = json.loads((HERE/'protocol.json').read_text())
OUT = ROOT/'runs/m6_explained'
DIMS = ['liq5','liq20','liq60','vol5','vol20','vol60']
METHODS = P['methods']
BASE = ['A','B','M6_q']
CHECK = ['net_return','turnover','cost','cash_weight','stale_weight']


def effective(w):
    return w/np.maximum(1., np.abs(w).sum(axis=1))[:,None]


def hold(dates, w, freq='Q'):
    return pd.DataFrame(w, index=dates).groupby(dates.to_period(freq)).transform('first').to_numpy()


def daily_signal(spread, length=126, observed=False):
    s = spread if observed else spread.fillna(0.)
    m = s.rolling(length, min_periods=101 if observed else length).mean().shift(2)
    scale = m.abs().expanding(250).quantile(.9)
    w = (m/scale.where(scale>0)).clip(-1,1).fillna(0.).to_numpy(copy=True)
    return m, scale, w


def prepare(market, dates):
    tab = pd.read_csv(ROOT/'runs/v5_long/m6_q/weights.csv', parse_dates=['date'])
    tab = tab[tab.market==market].set_index('date').sort_index()
    shadow = pd.concat([pd.read_parquet(ROOT/f'runs/{d}/shadow/{market}.parquet') for d in ['b_ml_v2','v5_long']])
    r = shadow.pivot(index='date', columns='candidate', values='net_return')
    spread = pd.DataFrame({k:r[k+'_high']-r[k+'_low'] for k in DIMS}).reindex(tab.index)
    m, scale, wd = daily_signal(spread)
    np.testing.assert_allclose(m,tab[[f'base_{k}' for k in DIMS]],rtol=0,atol=2e-16,equal_nan=True)
    wq = hold(tab.index,wd)
    np.testing.assert_allclose(wq,tab[[f'w_{k}' for k in DIMS]],rtol=0,atol=3e-12)
    u = effective(wq)
    pre = tab.online.to_numpy(bool)&(tab.index<pd.Timestamp(P['activation']))
    assert pre.any()
    static = u[pre].mean(axis=0)
    strength = np.abs(u).sum(axis=1)
    policies = {'M6_q':u}
    for name, keep in [('M2_q',[1,4]),('liq_only_q',[0,1,2]),('vol_only_q',[3,4,5])]:
        w = np.zeros_like(wq);w[:,keep] = wq[:,keep];policies[name] = effective(w)
    winner = np.zeros_like(wq);j = np.argmax(abs(wq),axis=1)
    winner[np.arange(len(wq)),j] = strength*np.sign(wq[np.arange(len(wq)),j])
    policies['winner_q'] = winner
    policies['equal_sign_q'] = np.sign(wq)*strength[:,None]/np.maximum(1,(wq!=0).sum(axis=1))[:,None]
    policies['reverse_q'] = -u
    policies['static_pre2022'] = np.broadcast_to(static,u.shape).copy()
    policies['static_direction_q'] = strength[:,None]*static/max(1e-12,abs(static).sum())
    policies['monthly'] = effective(hold(tab.index,wd,'M'))
    policies['weekly'] = effective(hold(tab.index,wd,'W-SUN'))
    policies['daily'] = effective(wd)
    fallback = {}
    for length in [63,252]:
        _,sc,w = daily_signal(spread,length)
        mask = sc.isna().to_numpy()|(sc.to_numpy()<=0)
        w[mask] = wd[mask]
        policies[f'lookback{length}_q'] = effective(hold(tab.index,w))
        fallback[str(length)] = int(mask[tab.index>=pd.Timestamp(P['activation'])].any(axis=1).sum())
    policies['strength_half'] = u.copy();policies['strength_double'] = u.copy()
    policies['shrink25_static'] = .75*u+.25*static
    _,_,wobs = daily_signal(spread,observed=True)
    policies['observed_only_q'] = effective(hold(tab.index,wobs))
    assert set(policies)==set(METHODS)-{'A','B'}
    assert max(np.abs(x).sum(axis=1).max() for x in policies.values())<=1+1e-12
    rows=[]
    for name,values in policies.items():
        d=pd.DataFrame(values,index=tab.index,columns=DIMS).loc[dates].rename_axis('date').reset_index()
        d.insert(1,'method',name);rows.append(d)
    prepared=pd.concat(rows,ignore_index=True)
    audit={'base_max_error':float(np.nanmax(abs(m.to_numpy()-tab[[f'base_{k}' for k in DIMS]].to_numpy()))),
           'raw_weight_max_error':float(np.max(abs(wq-tab[[f'w_{k}' for k in DIMS]].to_numpy()))),
           'static_vector':dict(zip(DIMS,static.tolist())), 'static_sessions':int(pre.sum()),
           'static_first':str(tab.index[pre][0].date()),'static_last':str(tab.index[pre][-1].date()),
           'fallback_sessions_by_lookback':fallback,
           'missing_shadow_cells':int(spread.isna().sum().sum()),
           'missing_shadow_sessions':int(spread.isna().any(axis=1).sum()),
           'shadow_sessions':len(spread)}
    detail=spread.add_prefix('spread_').join(m.add_prefix('mean_')).join(scale.add_prefix('scale_'))
    detail=detail.join(pd.DataFrame(wd,index=tab.index,columns=['daily_'+k for k in DIMS]))
    detail=detail.join(pd.DataFrame(wq,index=tab.index,columns=['quarter_'+k for k in DIMS]))
    return {k:pd.DataFrame(v,index=tab.index).loc[dates].to_numpy() for k,v in policies.items()},prepared,detail,audit


def clone(warm,nf,assets,cfg):
    mapping=np.concatenate([np.arange(BASE.index(m)*nf,(BASE.index(m)+1)*nf) if m in BASE else np.arange(2*nf,3*nf) for m in METHODS])
    result=Account(len(METHODS)*nf,assets,cfg)
    result.holdings[:]=warm.holdings[mapping];result.cash[:]=warm.cash[mapping]
    assert np.array_equal(result.holdings,warm.holdings[mapping])
    assert np.array_equal(result.cash,warm.cash[mapping])
    return result


def paths(market):
    cache=c.OUT/'cache'/market
    return [Path(__file__),HERE/'protocol.json',c.HERE/'research_engine.py',c.HERE/'study_common.py',
        ROOT/'src/factor_repair/execution.py',ROOT/'configs/unified_benchmark.json',
        cache/'frame.parquet',cache/'ranks.npy',cache/'tilts.npy',cache/'manifest.json',
        ROOT/'runs/v5_long/m6_q/weights.csv',ROOT/f'runs/v5_long/m6_q/{market}/g_style.parquet',
        *[ROOT/f'runs/{d}/{kind}/{market}.parquet' for d in ['b_ml_v2','v5_long'] for kind in ['raw','shadow']],
        ROOT/f'runs/v14_adaptive_timing/consistency_{market}.parquet',ROOT/f'runs/v14_adaptive_timing/consistency_{market}.json',
        ROOT/f'runs/v20_repair_necessity/{market}/baseline_daily.parquet']


def run(market,resume=False):
    started=time.monotonic();dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
    provenance={str(p.relative_to(ROOT)):c.sha(p) for p in paths(market)}
    mp=dest/'manifest.json'
    if resume and mp.exists():
        old=json.loads(mp.read_text())
        if old['sources']==provenance and all(c.sha(dest/k)==v for k,v in old['outputs'].items()):
            print(market,'verified completed',flush=True);return
    cache=c.OUT/'cache'/market;meta=json.loads((cache/'manifest.json').read_text())
    assert meta['sources']['native_inputs']==c.v18.fingerprint(c.PLAN,market)
    for name in ['frame.parquet','ranks.npy','tilts.npy']:assert c.sha(cache/name)==meta['outputs'][name]
    frame=pd.read_parquet(cache/'frame.parquet');data=execution_arrays(frame);dates=data['dates'];na=len(data['assets'])
    names=meta['factor_names'];nf=len(names);assert nf==41
    cfg=c.v18.study.configuration(c.PLAN,market);assert cfg.n_drop==int(np.ceil(.1*cfg.topk))
    ranks=np.load(cache/'ranks.npy',mmap_mode='r');native=np.load(cache/'tilts.npy',mmap_mode='r')
    style,saved=c.v18.load_style(frame,market);np.testing.assert_array_equal(saved,native[1])
    policies,prepared,signal,audit=prepare(market,dates)
    prepared.to_parquet(dest/'policies.parquet',index=False);signal.to_parquet(dest/'signals.parquet')
    oldpath=ROOT/f'runs/v14_adaptive_timing/consistency_{market}.parquet'
    oldmeta=json.loads(oldpath.with_suffix('.json').read_text());assert oldmeta['output_sha256']==c.sha(oldpath)
    old=pd.read_parquet(oldpath)
    frefs={m:old[old.method==m].set_index('date')[names].reindex(dates).to_numpy() for m in BASE}
    ref=c.native_daily(market)
    refs={m:ref[ref.framework==m].set_index('date')[CHECK].reindex(dates).to_numpy() for m in BASE}
    assert all(np.isfinite(x).all() for x in [*refs.values(),*frefs.values()])
    active_dates=dates[dates>=pd.Timestamp(P['activation'])];nt=len(active_dates)
    net=np.empty((nt,len(METHODS),nf));daily=np.empty((nt,len(METHODS),len(COLUMNS)))
    account=Account(3*nf,na,cfg);active=False;pos=0;factor_error=0.;daily_error=0.;gerror=0.;exit_excess=0
    bounds=np.r_[np.flatnonzero(np.r_[True,data['ti'][1:]!=data['ti'][:-1]]),len(frame)]
    diagnostics=[];corrs=[];indices=[COLUMNS.index(k) for k in CHECK]
    for t,date in enumerate(dates):
        lo,hi=bounds[t:t+2];eligible=np.flatnonzero(data['eligible'][t]);lookup={int(a):i for i,a in enumerate(data['ai'][lo:hi])}
        local=np.array([lookup[int(a)] for a in eligible],int);base=np.asarray(ranks[:,lo:hi])[:,local];x=style[lo:hi][local]
        if date>=pd.Timestamp(P['activation']) and not active:
            account=clone(account,nf,na,cfg);active=True
        methods=METHODS if active else BASE
        gb=np.asarray(native[0,lo:hi])[local];gm=np.asarray(native[1,lo:hi])[local]
        gerror=max(gerror,float(np.max(abs(x@policies['M6_q'][t]-gm))))
        gs={'B':gb,'M6_q':gm,'strength_half':gm,'strength_double':gm,'reverse_q':-gm}
        if active:
            for m in methods:
                if m not in gs and m!='A':gs[m]=np.asarray(x@policies[m][t],dtype=np.float32).astype(float)
        scores=np.concatenate([base if m=='A' else base*(1+({'strength_half':.25,'strength_double':1}.get(m,.5))*gs[m]) for m in methods])
        ranking=Ranking(scores,eligible,na,cfg.topk)
        fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        values,planned=account.step(ranking,fields);exit_excess=max(exit_excess,int(planned.max(initial=0)-cfg.n_drop))
        values=values.reshape(len(methods),nf,len(COLUMNS));means=values.mean(axis=1)
        for j,m in enumerate(BASE):
            factor_error=max(factor_error,float(np.max(abs(values[j,:,0]-frefs[m][t]))))
            daily_error=max(daily_error,float(np.max(abs(means[j,indices]-refs[m][t]))))
        if active:
            net[pos]=values[:,:,0];daily[pos]=means;pos+=1
            # Monthly first-session diagnostics; no outcome-based sampling.
            if t==0 or dates[t-1].to_period('M')!=date.to_period('M'):
                a=rankdata(base,axis=1);b=rankdata(scores[2*nf:3*nf],axis=1)
                a-=a.mean(axis=1)[:,None];b-=b.mean(axis=1)[:,None]
                den=np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1));rho=np.divide((a*b).sum(axis=1),den,out=np.full(nf,np.nan),where=den>0)
                topa=ranking.order[:nf,:cfg.topk];topm=ranking.order[2*nf:3*nf,:cfg.topk]
                ha=account.holdings[:nf]>1e-12;hm=account.holdings[2*nf:3*nf]>1e-12
                for f,name in enumerate(names):
                    diagnostics.append({'date':date,'factor':name,'spearman':rho[f],
                        'ideal_top_overlap':len(set(topa[f])&set(topm[f]))/cfg.topk,
                        'actual_name_overlap':int((ha[f]&hm[f]).sum())/max(1,int(hm[f].sum())),
                        'tilt_mean':float(gm.mean()),'tilt_sd':float(gm.std()),'tilt_q05':float(np.quantile(gm,.05)),
                        'tilt_q95':float(np.quantile(gm,.95))})
                corr=np.corrcoef(x.T);eig=np.linalg.eigvalsh(corr)
                row={'date':date,'effective_dimension':float(eig.sum()**2/(eig@eig))}
                row.update({f'{DIMS[i]}__{DIMS[j]}':float(corr[i,j]) for i in range(6) for j in range(6)})
                corrs.append(row)
        if t%252==0:print(market,str(date.date()),f'{time.monotonic()-started:.0f}s',flush=True)
    assert pos==nt and exit_excess==0
    assert factor_error<2e-11 and daily_error<2e-11,(market,factor_error,daily_error)
    assert gerror<6e-8,(market,gerror)
    f=pd.DataFrame(net.reshape(-1,nf),columns=names);f.insert(0,'method',np.tile(METHODS,nt));f.insert(0,'date',np.repeat(active_dates,len(METHODS)))
    f.to_parquet(dest/'factor_daily.parquet',index=False)
    d=pd.DataFrame(daily.reshape(-1,len(COLUMNS)),columns=COLUMNS);d.insert(0,'method',np.tile(METHODS,nt));d.insert(0,'date',np.repeat(active_dates,len(METHODS)))
    d.to_parquet(dest/'daily.parquet',index=False)
    pd.DataFrame(diagnostics).to_parquet(dest/'rank_diagnostics.parquet',index=False)
    pd.DataFrame(corrs).to_parquet(dest/'style_correlations.parquet',index=False)
    outputs={p.name:c.sha(p) for p in dest.glob('*.parquet')}
    mp.write_text(json.dumps({'market':market,'status':'complete','sources':provenance,'outputs':outputs,
        'methods':METHODS,'factor_names':names,'sessions':nt,'topk':cfg.topk,'n_drop':cfg.n_drop,
        'factor_daily_max_error':factor_error,'portfolio_daily_max_error':daily_error,
        'native_tilt_float32_max_error':gerror,'max_exit_excess':exit_excess,'activation_clone_error':0.,
        'signal_audit':audit,'seconds':time.monotonic()-started},indent=2)+'\n')
    print(market,'COMPLETE',f'{time.monotonic()-started:.0f}s','baseline errors',factor_error,daily_error,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--markets',nargs='+',default=P['markets'],choices=P['markets']);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    for market in args.markets:run(market,args.resume)
