"""Reviewer-requested timing and data-clock sensitivity replays, no source mutation.

All new policies are fixed in code before their outcomes are generated. They are
retrospective diagnostics, not a prospective parameter-selection experiment.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
ROOT=Path(os.environ.get('QUANTALEPH_ROOT',Path(__file__).resolve().parents[2]))
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'possible_dir/m6_explained')]
import numpy as np
import pandas as pd
import research as r
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import execution_arrays
from scripts import run_unified_study as study

PLAN=json.loads((ROOT/'configs/unified_benchmark.json').read_text())
DIRECTIONS=json.loads((ROOT/'runs/unified_six_markets/factor_directions.json').read_text())['directions']
MARKETS=list(PLAN['markets'])
DIMS=r.DIMS
CANDS=['original']+[k+'_'+s for k in DIMS for s in ['high','low']]
COLS={'liq5':'liq5','liq20':'liquidity','liq60':'liq60',
      'vol5':'vol5','vol20':'volatility','vol60':'vol60'}
ACTIVATE=pd.Timestamp('2022-07-01')
METHODS=['A','B','M6_q','B_1Q','B_4Q','B_settlement_2Q',
         'M6_semiannual','M6_full_2018','M6_full_2019','M6_zero_2019']
ANCHORS={k:('B' if k.startswith('B') else 'M6_q') for k in METHODS[3:]}
FIELDS=['can_buy','can_sell','mark_return','stale_mark','benchmark_return']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def full_shadows(market):
    dest=HERE/market;dest.mkdir(exist_ok=True)
    output=dest/'complete_shadows.parquet'
    if output.exists() and (dest/'shadow_audit.json').exists():
        audit=json.loads((dest/'shadow_audit.json').read_text())
        assert sha(output)==audit['output_sha256']
        return pd.read_parquet(output),audit
    start=time.monotonic();cfg=study.configuration(PLAN,market)
    hist=study.load(PLAN,market,cfg)
    begin=max('2018-01-01',PLAN['markets'][market]['start']) if market=='star50' else '2018-01-01'
    hist=hist[hist.date.between(begin,PLAN['end']) & (hist.label_end<=pd.Timestamp(PLAN['end']))].reset_index(drop=True)
    raw=pd.read_parquet(ROOT/f'runs/b_ml_v2/raw/{market}.parquet',columns=['date','asset','liq5','vol5'])
    new=pd.read_parquet(ROOT/f'runs/v5_long/raw/{market}.parquet',columns=['date','asset','liq60','vol60'])
    for a in [raw,new]:a['date']=pd.to_datetime(a.date).astype(hist.date.dtype)
    hist=hist.merge(raw,on=['date','asset'],how='left',validate='one_to_one').merge(new,on=['date','asset'],how='left',validate='one_to_one')
    extra=['liq5','vol5','liq60','vol60'];hist[extra]=hist[extra].fillna(0.)
    cfg=replace(cfg,features={**cfg.features,**{k:k for k in extra}})
    data=execution_arrays(hist);dates=data['dates'];na=len(data['assets']);nf=len(cfg.factors)
    labels=hist.groupby('date').label_end.max().reindex(dates)
    old=pd.concat([pd.read_parquet(ROOT/f'runs/{v}/shadow/{market}.parquet') for v in ['b_ml_v2','v5_long']])
    old=old[old.candidate.isin(CANDS)].pivot(index='date',columns='candidate',values='net_return').reindex(columns=CANDS)
    out=np.full((len(dates),2,len(CANDS)),np.nan)
    acc=r.Account(2*len(CANDS)*nf,na,cfg)
    bounds=np.r_[0,np.flatnonzero(np.diff(data['ti']))+1,len(hist)]
    err=0.;exit_excess=0;original_count=0
    for quarter,ix in hist.groupby(hist.date.dt.to_period('Q')).indices.items():
        part=hist.iloc[ix].reset_index(drop=True)
        ev=Evaluator(Panel(part,{'part':part},{},{}),cfg);ev.set_factor_directions(DIRECTIONS)
        env=ev.env('part');base=np.array([env[f] for f in cfg.factors]);styles={k:env[v] for k,v in COLS.items()}
        part_offset=ix[0]
        for date in pd.DatetimeIndex(part.date.unique()):
            t=dates.get_loc(date);lo,hi=bounds[t:t+2];local_lo,local_hi=lo-part_offset,hi-part_offset
            eligible=np.flatnonzero(data['eligible'][t]);lookup=np.full(na,-1,int);lookup[data['ai'][lo:hi]]=np.arange(hi-lo)
            loc=lookup[eligible];assert (loc>=0).all()
            b=base[:,local_lo:local_hi][:,loc]
            vectors=[b]
            for k in DIMS:
                x=styles[k][local_lo:local_hi][loc]
                vectors += [b*(1+.5*(x>0)),b*(1+.5*(x<0))]
            score=np.concatenate(vectors)
            active19=date>=pd.Timestamp('2019-01-01')
            # Unstarted 2019 accounts stay all cash and do not trade.
            both=np.concatenate([score,score if active19 else np.zeros_like(score)])
            values,planned=acc.step(r.Ranking(both,eligible,na,cfg.topk),{k:data[k][t] for k in FIELDS})
            exit_excess=max(exit_excess,int(planned.max())-cfg.n_drop)
            out[t]=values.reshape(2,len(CANDS),nf,len(r.COLUMNS))[:,:,:,0].mean(axis=2)
            if not active19:out[t,1]=np.nan
            if date in old.index:
                delta=np.abs(out[t,0]-old.loc[date].to_numpy())
                err=max(err,float(np.nanmax(delta)));original_count+=int(np.isfinite(delta).sum())
        if quarter.quarter in [2,4]:print('shadow',market,str(quarter),f'{time.monotonic()-start:.1f}s','observed error',err,flush=True)
    assert err<2e-11,(market,err)
    assert exit_excess==0
    records=[]
    for j,inception in enumerate(['2018','2019']):
        z=pd.DataFrame(out[:,j],index=dates,columns=CANDS).dropna(how='all')
        z=z.rename_axis('order_date').reset_index();z['settlement_date']=labels.reindex(z.order_date).to_numpy();z['inception']=inception
        records.append(z)
    output_frame=pd.concat(records,ignore_index=True);output_frame.to_parquet(output,index=False)
    crossed=(pd.DatetimeIndex(output_frame.order_date).to_period('Q')!=pd.DatetimeIndex(output_frame.settlement_date).to_period('Q'))
    audit={'market':market,'observed_archived_account_days':original_count,'max_archived_daily_error':err,
           'restored_crossquarter_rows_by_inception':output_frame.assign(crossed=crossed).groupby('inception').crossed.sum().astype(int).to_dict(),
           'start_2018':str(dates[0].date()),'start_2019':str(output_frame[output_frame.inception=='2019'].order_date.min().date()),
           'seconds':time.monotonic()-start,'output_sha256':sha(output),'script_sha256':sha(__file__),
           'directions_sha256':sha(ROOT/'runs/unified_six_markets/factor_directions.json'),
           'max_exit_excess':exit_excess}
    (dest/'shadow_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return output_frame,audit

def choose(qreturns,quarters,lookback):
    pairs={'liquidity_high_soft':'liq20_high','liquidity_low_soft':'liq20_low','volatility_high_soft':'vol20_high','volatility_low_soft':'vol20_low'}
    # Preserve B's fixed candidate tie order from source.
    order=list(study.CANDIDATES)
    rows=[]
    for q in quarters:
        past=qreturns.reindex([q-j for j in range(lookback,0,-1)])
        choice='original';score=0.
        if len(past)==lookback and past.notna().all().all():
            s=pd.Series({k:(past[v]-past.original).mean() for k,v in pairs.items()}).reindex(order)
            if s.max()>0:choice=str(s.idxmax());score=float(s.max())
        rows.append({'quarter':str(q),'candidate':choice,'gain':score})
    return pd.DataFrame(rows).set_index('quarter')

def policies(market,dates,full):
    tab=pd.read_csv(ROOT/'runs/v5_long/m6_q/weights.csv',parse_dates=['date'])
    tab=tab[tab.market==market].set_index('date').sort_index()
    old=pd.concat([pd.read_parquet(ROOT/f'runs/{v}/shadow/{market}.parquet') for v in ['b_ml_v2','v5_long']])
    wide=old.pivot(index='date',columns='candidate',values='net_return').reindex(tab.index)
    spread=pd.DataFrame({k:wide[k+'_high']-wide[k+'_low'] for k in DIMS})
    _,_,wd=r.daily_signal(spread)
    wq=r.hold(tab.index,wd);np.testing.assert_allclose(wq,tab[['w_'+k for k in DIMS]],atol=3e-12,rtol=0)
    half=pd.Series(np.arange(len(tab)),index=tab.index).groupby(tab.index.year*2+(tab.index.month>6)).transform('first').to_numpy()
    result={'M6_semiannual':r.effective(wd[half])}
    for inception,zero in [('2018',False),('2019',False),('2019',True)]:
        z=full[full.inception==inception].set_index('order_date').sort_index()
        x=pd.DataFrame({k:z[k+'_high']-z[k+'_low'] for k in DIMS})
        if zero:
            crossed=(z.index.to_period('Q')!=pd.DatetimeIndex(z.settlement_date).to_period('Q'))
            x.loc[crossed]=0.
        _,_,w=r.daily_signal(x)
        pol=pd.DataFrame(r.effective(r.hold(x.index,w)),index=x.index).reindex(tab.index).fillna(0).to_numpy()
        result[f'M6_{"zero" if zero else "full"}_{inception}']=pol
    qlist=pd.PeriodIndex(dates.to_period('Q').unique())
    h=pd.read_csv(ROOT/f'runs/unified_six_markets/{market}/candidate_history.csv')
    qr=h.pivot(index='quarter',columns='candidate',values='return')
    rename={'liquidity_high_soft':'liq20_high','liquidity_low_soft':'liq20_low','volatility_high_soft':'vol20_high','volatility_low_soft':'vol20_low'}
    qr=qr.rename(columns=rename);qr.index=pd.PeriodIndex(qr.index,freq='Q')
    selections={f'B_{j}Q':choose(qr,qlist,j) for j in [1,2,4]}
    native=pd.read_csv(ROOT/f'runs/unified_six_markets/{market}/base_operations.csv').set_index('quarter').candidate
    assert selections['B_2Q'].candidate.equals(native.reindex(selections['B_2Q'].index)),market
    z=full[full.inception=='2019'].set_index('settlement_date')
    # Calendar-quarter evidence is grouped by actual settlement, including the
    # preceding quarter's final order once that return has become observable.
    settled=(1+z[['original','liq20_high','liq20_low','vol20_high','vol20_low']]).groupby(z.index.to_period('Q')).prod()-1
    selections['B_settlement_2Q']=choose(settled,qlist,2)
    policy={k:pd.DataFrame(v,index=tab.index).loc[dates].to_numpy() for k,v in result.items()}
    choice_frame=pd.concat([v.rename_axis('quarter').reset_index().assign(method=k) for k,v in selections.items()],ignore_index=True)
    return policy,{k:v.candidate.to_dict() for k,v in selections.items()},choice_frame

def deploy(market,full):
    start=time.monotonic();dest=HERE/market
    if (dest/'deployment_audit.json').exists():return
    cache=r.c.OUT/'cache'/market;meta=json.loads((cache/'manifest.json').read_text())
    frame=pd.read_parquet(cache/'frame.parquet');data=execution_arrays(frame);dates=data['dates'];na=len(data['assets']);nf=41
    cfg=study.configuration(PLAN,market)
    ranks=np.load(cache/'ranks.npy',mmap_mode='r');native=np.load(cache/'tilts.npy',mmap_mode='r')
    style,saved=r.c.v18.load_style(frame,market);np.testing.assert_array_equal(saved,native[1])
    pol,choices,choiceframe=policies(market,dates,full);choiceframe.to_csv(dest/'choices.csv',index=False)
    ref=r.c.native_daily(market);refs={m:ref[ref.framework==m].set_index('date').reindex(dates) for m in METHODS[:3]}
    acc=r.Account(3*nf,na,cfg);active=False;rows=[];frows=[];error=0.;clonerr=0.;caperr=0
    bounds=np.r_[0,np.flatnonzero(np.diff(data['ti']))+1,len(frame)]
    map_b={'liquidity_high_soft':(1,1),'liquidity_low_soft':(1,-1),'volatility_high_soft':(4,1),'volatility_low_soft':(4,-1)}
    for t,date in enumerate(dates):
        lo,hi=bounds[t:t+2];eligible=np.flatnonzero(data['eligible'][t]);lookup=np.full(na,-1,int);lookup[data['ai'][lo:hi]]=np.arange(hi-lo);loc=lookup[eligible]
        b=np.asarray(ranks[:,lo:hi])[:,loc];x=style[lo:hi][loc]
        if date>=ACTIVATE and not active:
            mapping=np.concatenate([np.arange(j*nf,(j+1)*nf) for j in range(3)]+[np.arange(METHODS[:3].index(ANCHORS[m])*nf,(METHODS[:3].index(ANCHORS[m])+1)*nf) for m in METHODS[3:]])
            z=r.Account(len(METHODS)*nf,na,cfg);z.holdings[:]=acc.holdings[mapping];z.cash[:]=acc.cash[mapping]
            clonerr=max(float(abs(z.holdings-acc.holdings[mapping]).max()),float(abs(z.cash-acc.cash[mapping]).max()))
            acc=z;active=True
        methods=METHODS if active else METHODS[:3]
        gs={'B':np.asarray(native[0,lo:hi])[loc],'M6_q':np.asarray(native[1,lo:hi])[loc]}
        if active:
            for m in methods[3:]:
                if m.startswith('B'):
                    c=choices[m][str(date.to_period('Q'))]
                    gs[m]=np.zeros(len(loc)) if c=='original' else (x[:,map_b[c][0]]*map_b[c][1]>0).astype(float)
                else:gs[m]=(x@pol[m][t]).astype(np.float32).astype(float)
        score=np.concatenate([b if m=='A' else b*(1+.5*gs[m]) for m in methods])
        vals,planned=acc.step(r.Ranking(score,eligible,na,cfg.topk),{k:data[k][t] for k in FIELDS})
        vals=vals.reshape(len(methods),nf,len(r.COLUMNS));means=vals.mean(axis=1)
        for j,m in enumerate(METHODS[:3]):error=max(error,abs(means[j,0]-refs[m].iloc[t].net_return))
        caperr=max(caperr,int(planned.max())-cfg.n_drop)
        if active:
            d=pd.DataFrame(means,columns=r.COLUMNS).assign(date=date,method=methods)
            rows.append(d)
            f=pd.DataFrame(vals[:,:,0],columns=meta['factor_names']).assign(date=date,method=methods);frows.append(f)
        if t%500==0:print('deploy',market,str(date.date()),f'{time.monotonic()-start:.1f}s',flush=True)
    assert error<2e-11,(market,error)
    assert clonerr==0 and caperr==0
    daily=pd.concat(rows,ignore_index=True);daily.to_parquet(dest/'daily.parquet',index=False)
    pd.concat(frows,ignore_index=True).to_parquet(dest/'factor_daily.parquet',index=False)
    audit={'market':market,'max_native_net_error':float(error),'clone_error':clonerr,'max_exit_excess':caperr,
           'methods':METHODS,'activation':str(ACTIVATE.date()),'anchors':ANCHORS,'seconds':time.monotonic()-start,
           'daily_sha256':sha(dest/'daily.parquet'),'script_sha256':sha(__file__)}
    (dest/'deployment_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('COMPLETE',market,'deployment_seconds',audit['seconds'],flush=True)

def summarize():
    monthly=[];summary=[];shadow=[]
    for market in MARKETS:
        if not (HERE/market/'daily.parquet').exists():continue
        d=pd.read_parquet(HERE/market/'daily.parquet')
        d=d[d.date.between('2022-07-01','2026-04-30')]
        # The pivot's index is sorted; use that index explicitly for month keys.
        wide=d.pivot(index='date',columns='method',values='net_return').sort_index()
        t=(1+wide).groupby(wide.index.to_period('M')).prod()-1
        assert len(t)==46
        monthly.append(t.rename_axis('month').reset_index().assign(market=market))
        for m in METHODS[3:]:
            anchor=ANCHORS[m];delta=100*(t[m]-t[anchor])
            summary.append({'market':market,'method':m,'reference':anchor,'months':len(t),
                'mean_delta_pp':delta.mean(),'win_pct':100*(delta>1e-10).mean(),
                'net_return_pct':100*((1+wide[m]).prod()-1),'reference_return_pct':100*((1+wide[anchor]).prod()-1)})
        a=json.loads((HERE/market/'shadow_audit.json').read_text());shadow.append(a)
    if monthly:
        pd.concat(monthly,ignore_index=True).to_csv(HERE/'monthly_returns.csv',index=False)
        s=pd.DataFrame(summary);s.to_csv(HERE/'account_sensitivities.csv',index=False)
        s.groupby(['method','reference'])[['mean_delta_pp','win_pct']].mean().reset_index().to_csv(HERE/'account_sensitivity_mean.csv',index=False)
        (HERE/'shadow_audits.json').write_text(json.dumps(shadow,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--markets',nargs='+',default=MARKETS);p.add_argument('--summarize-only',action='store_true');args=p.parse_args()
    if not args.summarize_only:
        for m in args.markets:
            full,audit=full_shadows(m);deploy(m,full)
    summarize()
