#!/usr/bin/env python3
"""Prespecified controlled replays for M6's incremental profit mechanisms."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import research as r

HERE=Path(__file__).resolve().parent;ROOT=r.ROOT
P=json.loads((HERE/'mechanism_protocol.json').read_text())
OUT=ROOT/'runs/m6_explained/mechanism'
DIMS=r.DIMS
WINDOWS={5:[0,3],20:[1,4],60:[2,5]}
SUBSETS=[combo for n in [1,2,3] for combo in itertools.combinations([5,20,60],n)]


def subset_name(combo):
    return 'M6_q' if len(combo)==3 else ('M2_q' if combo==(20,) else 'W'+'_'.join(map(str,combo)))


def specs():
    result={'A':('A','native',.5),'B':('B','native',.5),'M6_q':('M6_q','native',.5)}
    for k in ['B_ramp','B_cont','B_shadow_cont','M2_Awinner','M2_raw_winner','M2_scaled_winner_full','M2_winner']:
        result[k]=(k,'ramp' if k=='B_ramp' else 'linear',.5)
    for combo in SUBSETS:
        name=subset_name(combo)
        if name!='M6_q':result[name]=(name,'linear',.5);result[name+'_G']=(name+'_G','linear',.5)
    for k in ['M6_winner','M6_equal','M6_reverse','M6_lag4Q']:
        result[k]=(k,'linear',.5)
    result['M6_weak']=('M6_q','native',.2)
    for base in ['M2_q','M2_winner','M6_q','M6_winner']:
        result[base+'_binary']=(base,'binary',.5)
    for dim in DIMS:
        result['single_'+dim]=('single_'+dim,'linear',.5)
        result['drop_'+dim]=('drop_'+dim,'linear',.5)
    for key in ['B_ramp','B_cont','M2_q','M6_q']:
        result['branch_'+key]=result[key]
    return result


SPECS=specs();METHODS=list(SPECS)
BRANCHES=[k for k in METHODS if k.startswith('branch_')]
ORDINARY=[k for k in METHODS if k not in BRANCHES]


def matched_strength(w,strength):
    den=abs(w).sum(axis=1)
    return np.divide(w,den[:,None],out=np.zeros_like(w),where=den[:,None]>0)*strength[:,None]


def winner(w,strength=None):
    ix=np.argmax(abs(w),axis=1);out=np.zeros_like(w)
    mag=np.ones(len(w)) if strength is None else strength
    out[np.arange(len(w)),ix]=np.sign(w[np.arange(len(w)),ix])*mag
    return out


def build_policies(wide,bchoices):
    spread=pd.DataFrame({k:wide[k+'_high']-wide[k+'_low'] for k in DIMS})
    mean,_,wd=r.daily_signal(spread);w=r.hold(wide.index,wd)
    native=r.effective(w);strength=abs(native).sum(axis=1)
    pol={'M6_q':native};raws={}
    for combo in SUBSETS:
        name=subset_name(combo);keep=[i for win in combo for i in WINDOWS[win]]
        z=np.zeros_like(w);z[:,keep]=w[:,keep];raws[name]=z
        pol[name]=r.effective(z)
        if len(combo)<3:pol[name+'_G']=matched_strength(z,strength)
    for j,dim in enumerate(DIMS):
        single=np.zeros_like(w);single[:,j]=w[:,j]
        drop=w.copy();drop[:,j]=0.
        pol['single_'+dim]=matched_strength(single,strength)
        pol['drop_'+dim]=matched_strength(drop,strength)
    w2=raws['M2_q'];g2=abs(pol['M2_q']).sum(axis=1)
    rawmean=r.hold(wide.index,mean.fillna(0).to_numpy()).copy();rawmean[:,[0,2,3,5]]=0.
    pol['M2_raw_winner']=winner(rawmean)
    pol['M2_scaled_winner_full']=winner(w2)
    pol['M2_winner']=winner(w2,g2)
    pol['M6_winner']=winner(w,strength)
    pol['M6_equal']=np.sign(w)*strength[:,None]/np.maximum(1,(w!=0).sum(axis=1))[:,None]
    pol['M6_reverse']=-native
    first=pd.DataFrame(w,index=wide.index,columns=DIMS).groupby(wide.index.to_period('Q')).first()
    lag=first.reindex(pd.period_range(first.index[0],first.index[-1],freq='Q')).shift(4).fillna(0.)
    pol['M6_lag4Q']=r.effective(lag.reindex(wide.index.to_period('Q')).to_numpy())
    # Four candidate-minus-A daily mean signals, all on the same shadow inception.
    pairs=[('liq20_high',1,1.),('liq20_low',1,-1.),('vol20_high',4,1.),('vol20_low',4,-1.)]
    excess=pd.DataFrame({k:wide[k]-wide.original for k,_,_ in pairs})
    means=excess.fillna(0).rolling(126).mean().shift(2).fillna(0).to_numpy()
    choice=np.argmax(means,axis=1);gain=means[np.arange(len(wide)),choice]
    wa=np.zeros_like(w)
    for k,(_,j,sign) in enumerate(pairs):wa[(choice==k)&(gain>0),j]=sign
    pol['M2_Awinner']=r.hold(wide.index,wa)
    nativechoice=np.zeros_like(w);shadowchoice=np.zeros_like(w)
    mapper={'liquidity_high_soft':(1,1.),'liquidity_low_soft':(1,-1.),
            'volatility_high_soft':(4,1.),'volatility_low_soft':(4,-1.)}
    qinput=wide[['original',*[k for k,_,_ in pairs]]].copy()
    qlabels=wide.index.to_period('Q')
    # A quarter's final open-to-next-open label settles in the next quarter.
    # Real shadow files already omit it; enforce the cutoff for synthetic checks too.
    qinput.loc[np.r_[qlabels[1:]!=qlabels[:-1],True]]=np.nan
    qreturns=(1+qinput).groupby(qlabels).prod()-1
    qex=qreturns[[k for k,_,_ in pairs]].sub(qreturns.original,axis=0)
    quarter=wide.index.to_period('Q');records=[]
    for q in quarter.unique():
        mask=quarter==q;name=bchoices.get(str(q),'original')
        if name in mapper:
            j,sign=mapper[name];nativechoice[mask,j]=sign
        evidence=qex.reindex([q-2,q-1]);shadow_name='original'
        if evidence.notna().all().all():
            avg=evidence.mean(axis=0);j=int(np.argmax(avg.to_numpy()))
            if avg.iloc[j]>0:
                shadow_name,dim,sign=pairs[j];shadowchoice[mask,dim]=sign
        records.append({'quarter':str(q),'B_choice':name,'shadow_B_choice':shadow_name})
    pol['B_ramp']=nativechoice;pol['B_cont']=nativechoice;pol['B_shadow_cont']=shadowchoice
    for name,p in pol.items():
        assert np.isfinite(p).all() and abs(p).sum(axis=1).max()<=1+1e-12,name
    return pol,pd.DataFrame(w,index=wide.index,columns=DIMS),pd.DataFrame(records)


def paths(market):
    cache=r.c.OUT/'cache'/market
    return [Path(__file__),HERE/'mechanism_protocol.json',HERE/'research.py',
        r.c.HERE/'research_engine.py',r.c.HERE/'study_common.py',ROOT/'src/factor_repair/execution.py',
        ROOT/'configs/unified_benchmark.json',*[cache/k for k in ['frame.parquet','ranks.npy','tilts.npy','manifest.json']],
        ROOT/'runs/v5_long/m6_q/weights.csv',ROOT/f'runs/v5_long/m6_q/{market}/g_style.parquet',
        ROOT/f'runs/unified_six_markets/{market}/base_operations.csv',
        *[ROOT/f'runs/{d}/{kind}/{market}.parquet' for d in ['b_ml_v2','v5_long'] for kind in ['raw','shadow']],
        ROOT/f'runs/v14_adaptive_timing/consistency_{market}.parquet',ROOT/f'runs/v14_adaptive_timing/consistency_{market}.json',
        ROOT/f'runs/v20_repair_necessity/{market}/baseline_daily.parquet']


def run(market,resume=False):
    start=time.monotonic();dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
    sources={str(p.relative_to(ROOT)):r.c.sha(p) for p in paths(market)}
    mp=dest/'manifest.json'
    if resume and mp.exists():
        old=json.loads(mp.read_text())
        if old['sources']==sources and all(r.c.sha(dest/k)==v for k,v in old['outputs'].items()):
            print(market,'verified completed',flush=True);return
    print(market,'START',len(METHODS),'policies',flush=True)
    cache=r.c.OUT/'cache'/market;meta=json.loads((cache/'manifest.json').read_text())
    assert meta['sources']['native_inputs']==r.c.v18.fingerprint(r.c.PLAN,market)
    for k in ['frame.parquet','ranks.npy','tilts.npy']:assert r.c.sha(cache/k)==meta['outputs'][k]
    frame=pd.read_parquet(cache/'frame.parquet');data=r.execution_arrays(frame);dates=data['dates']
    names=meta['factor_names'];nf=len(names);na=len(data['assets']);nm=len(METHODS);nt=len(dates);assert nf==41
    asset_names=np.asarray(data['assets'])
    assert np.min(data['mark_return'])>-1
    cfg=r.c.v18.study.configuration(r.c.PLAN,market);assert cfg.n_drop==int(np.ceil(.1*cfg.topk))
    ranks=np.load(cache/'ranks.npy',mmap_mode='r');native=np.load(cache/'tilts.npy',mmap_mode='r')
    style,saved=r.c.v18.load_style(frame,market);np.testing.assert_array_equal(saved,native[1])
    tab=pd.read_csv(ROOT/'runs/v5_long/m6_q/weights.csv',parse_dates=['date'])
    tab=tab[tab.market==market].set_index('date').sort_index()
    shadows=pd.concat([pd.read_parquet(ROOT/f'runs/{d}/shadow/{market}.parquet') for d in ['b_ml_v2','v5_long']])
    wide=shadows.pivot(index='date',columns='candidate',values='net_return').reindex(tab.index)
    choices=pd.read_csv(ROOT/f'runs/unified_six_markets/{market}/base_operations.csv').set_index('quarter').candidate.to_dict()
    policies,raw,choiceaudit=build_policies(wide,choices)
    rawerror=float(abs(raw.to_numpy()-tab[['w_'+k for k in DIMS]].to_numpy()).max());assert rawerror<3e-12
    pol={k:pd.DataFrame(v,index=tab.index,columns=DIMS).loc[dates].to_numpy() for k,v in policies.items()}
    long=pd.concat([pd.DataFrame(v,index=dates,columns=DIMS).rename_axis('date').reset_index().assign(method=k) for k,v in pol.items()],ignore_index=True)
    long.to_parquet(dest/'policies.parquet',index=False);choiceaudit.to_csv(dest/'choices.csv',index=False)
    wide.to_parquet(dest/'shadow_daily.parquet')
    oldpath=ROOT/f'runs/v14_adaptive_timing/consistency_{market}.parquet'
    assert json.loads(oldpath.with_suffix('.json').read_text())['output_sha256']==r.c.sha(oldpath)
    old=pd.read_parquet(oldpath);ref=r.c.native_daily(market)
    frefs={m:old[old.method==m].set_index('date')[names].reindex(dates).to_numpy() for m in r.BASE}
    refs={m:ref[ref.framework==m].set_index('date')[r.CHECK].reindex(dates).to_numpy() for m in r.BASE}
    assert all(np.isfinite(v).all() for v in [*frefs.values(),*refs.values()])
    net=np.empty((nt,nm,nf));daily=np.empty((nt,nm,len(r.COLUMNS)))
    account=r.Account(nm*nf,na,cfg);bounds=np.r_[np.flatnonzero(np.r_[True,data['ti'][1:]!=data['ti'][:-1]]),len(frame)]
    indices=[r.COLUMNS.index(k) for k in r.CHECK];ferr=derr=gerr=pnlerr=brancherr=0.;exit_excess=0
    diagnostics=[];stocks=[];fees=[];extremes=[]
    monitor=['B','B_ramp','B_cont','M2_q','M6_q','M6_winner','M6_q_binary','M6_weak']
    for t,date in enumerate(dates):
        lo,hi=bounds[t:t+2];eligible=np.flatnonzero(data['eligible'][t]);assets=data['ai'][lo:hi]
        lookup={int(a):i for i,a in enumerate(assets)};local=np.array([lookup[int(a)] for a in eligible],int)
        base=np.asarray(ranks[:,lo:hi])[:,local];x=style[lo:hi][local]
        gm=np.asarray(native[1,lo:hi])[local];gb=np.asarray(native[0,lo:hi])[local]
        gerr=max(gerr,float(abs(x@pol['M6_q'][t]-gm).max()))
        gs={'A':np.zeros(len(eligible)),'B':gb,'M6_q':gm,'M6_weak':gm}
        for method,(key,kind,lam) in SPECS.items():
            if method.startswith('branch_') or method in gs:continue
            g=(np.sign(x) if kind=='binary' else x)@pol[key][t]
            if kind=='ramp':g=.5*(abs(pol[key][t]).sum()+g)
            gs[method]=g.astype(np.float32).astype(float)
        # A branch starts from B's actual incoming cash/positions, not a fabricated reset return.
        first=t==0 or dates[t-1].to_period('Q')!=date.to_period('Q')
        for method in BRANCHES:
            j=METHODS.index(method);source=method.removeprefix('branch_');gs[method]=gs[source]
            if first:
                account.holdings[j*nf:(j+1)*nf]=account.holdings[nf:2*nf]
                account.cash[j*nf:(j+1)*nf]=account.cash[nf:2*nf]
                brancherr=max(brancherr,float(abs(account.holdings[j*nf:(j+1)*nf]-account.holdings[nf:2*nf]).max()))
        scores=np.concatenate([base if m=='A' else base*(1+SPECS[m][2]*gs[m]) for m in METHODS])
        ranking=r.Ranking(scores,eligible,na,cfg.topk)
        nav=account.cash+account.holdings.sum(axis=1)
        fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        values,planned=account.step(ranking,fields)
        exit_excess=max(exit_excess,int(planned.max(initial=0)-cfg.n_drop))
        values=values.reshape(nm,nf,len(r.COLUMNS));means=values.mean(axis=1)
        net[t]=values[:,:,0];daily[t]=means
        for j,m in enumerate(r.BASE):
            ferr=max(ferr,float(abs(values[j,:,0]-frefs[m][t]).max()))
            derr=max(derr,float(abs(means[j,indices]-refs[m][t]).max()))
        # Recover actual posttrade weights before the mark; all returns are >-1.
        ret=fields['mark_return'];post={}
        for m in ['B','M6_q']:
            j=METHODS.index(m);sl=slice(j*nf,(j+1)*nf)
            post[m]=(account.holdings[sl]/(1+ret)[None,:]/nav[sl,None]).mean(axis=0)
        dw=post['M6_q']-post['B'];pnl=dw*ret
        fee=means[2,r.COLUMNS.index('cost')]-means[1,r.COLUMNS.index('cost')]
        err=abs(pnl.sum()-fee-(means[2,0]-means[1,0]));pnlerr=max(pnlerr,float(err))
        dense=np.zeros((na,6));dense[assets]=style[lo:hi]
        groups=np.where(data['eligible'][t],(dense[:,1]>=0).astype(int)*2+(dense[:,4]>=0).astype(int),4)
        ix=np.flatnonzero((abs(dw)>1e-14)|(abs(ret)>.5)&((post['B']+post['M6_q'])>1e-14))
        stocks.append(pd.DataFrame({'date':date,'asset':asset_names[ix], 'delta_weight':dw[ix],
            'B_weight':post['B'][ix],'M6_weight':post['M6_q'][ix], 'mark_return':ret[ix],
            'delta_pnl':pnl[ix],'group':groups[ix].astype(np.int8)}))
        fees.append({'date':date,'fee_difference':fee,'net_difference':means[2,0]-means[1,0]})
        bad=np.flatnonzero(abs(ret)>.5)
        if len(bad):extremes.append(pd.DataFrame({'date':date,'asset':asset_names[bad],'return':ret[bad],
            'eligible':data['eligible'][t][bad],'B_weight':post['B'][bad],'M6_weight':post['M6_q'][bad],
            'delta_pnl':pnl[bad]}))
        if first or t==0 or dates[t-1].to_period('M')!=date.to_period('M'):
            for m in monitor:
                j=METHODS.index(m);sl=slice(j*nf,(j+1)*nf)
                held=(account.holdings[sl]/(1+ret)[None,:]/nav[sl,None]).mean(axis=0)
                row={'date':date,'method':m,'tilt_sd':float(np.std(gs[m])),
                    'score_multiplier_sd':float(np.std(SPECS[m][2]*gs[m])),
                    'target_overlap_B':float(np.mean([len(set(ranking.order[j*nf+k,:cfg.topk])&set(ranking.order[nf+k,:cfg.topk]))/cfg.topk for k in range(nf)]))}
                row.update({dim:float(held@dense[:,k]) for k,dim in enumerate(DIMS)})
                diagnostics.append(row)
        if t%252==0:print(market,str(date.date()),f'{time.monotonic()-start:.0f}s',flush=True)
    assert ferr<2e-11 and derr<2e-11 and gerr<6e-8,(market,ferr,derr,gerr)
    assert pnlerr<2e-12 and exit_excess==0 and brancherr==0,(pnlerr,exit_excess,brancherr)
    for name,arr,cols in [('factor_daily',net,names),('daily',daily,r.COLUMNS)]:
        d=pd.DataFrame(arr.reshape(-1,len(cols)),columns=cols);d.insert(0,'method',np.tile(METHODS,nt));d.insert(0,'date',np.repeat(dates,nm))
        d.to_parquet(dest/(name+'.parquet'),index=False)
    pd.concat(stocks,ignore_index=True).to_parquet(dest/'stock_contributions.parquet',index=False)
    pd.DataFrame(fees).to_parquet(dest/'fee_contributions.parquet',index=False)
    pd.DataFrame(diagnostics).to_parquet(dest/'diagnostics.parquet',index=False)
    (pd.concat(extremes,ignore_index=True) if extremes else pd.DataFrame(columns=['date','asset','return','eligible','B_weight','M6_weight','delta_pnl'])).to_csv(dest/'extreme_returns.csv',index=False)
    outputs={p.name:r.c.sha(p) for p in dest.iterdir() if p.suffix in ['.parquet','.csv']}
    mp.write_text(json.dumps({'status':'complete','market':market,'sources':sources,'outputs':outputs,'methods':METHODS,
        'ordinary':ORDINARY,'quarter_branches':BRANCHES,'specs':SPECS,'factor_names':names,'sessions':nt,
        'topk':cfg.topk,'n_drop':cfg.n_drop,'factor_daily_max_error':ferr,'portfolio_daily_max_error':derr,
        'native_tilt_max_error':gerr,'native_raw_weight_max_error':rawerror,'pnl_identity_max_error':pnlerr,
        'quarter_branch_state_error':brancherr,'max_exit_excess':exit_excess,'seconds':time.monotonic()-start},indent=2)+'\n')
    print(market,'COMPLETE',f'{time.monotonic()-start:.0f}s','native errors',ferr,derr,'pnl',pnlerr,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--markets',nargs='+',default=P['markets'],choices=P['markets'])
    parser.add_argument('--resume',action='store_true');parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    if args.workers==1:
        for m in args.markets:run(m,args.resume)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(run,m,args.resume) for m in args.markets]
            for j in jobs:j.result()
