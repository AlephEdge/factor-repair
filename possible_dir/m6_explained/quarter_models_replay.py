#!/usr/bin/env python3
"""Frozen model quarterly postmortem: faithful replay, interventions and exact holdings PnL."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import mechanism_replay as m

HERE=m.HERE;ROOT=m.ROOT;OUT=ROOT/'runs/m6_explained/quarter_models'
P=json.loads((HERE/'quarter_models_protocol.json').read_text())
DIMS=['liq1','liq5','liq20','liq60','vol1','vol5','vol20','vol60']
PRIMARY=P['primary'];MODELS=PRIMARY+P['supporting'];BASE=['A','B','M6_q'];NATIVE=BASE+MODELS
FAMILY=['B','M6_q',*PRIMARY]
METHODS=NATIVE+[f'{k}_{fam}' for k in FAMILY for fam in ['liq','vol']]+[k+'_G6' for k in PRIMARY]+[
 f'{k}_{swap}' for k in ['Kalman_exp','FFN_q'] for swap in ['ownsign_M6abs','M6sign_ownabs']]+['Tree_S1_quarter']+[
 f'{k}_from_{ref}' for k in PRIMARY for ref in ['B','M6_q']]
IDX={k:i for i,k in enumerate(METHODS)}
SOURCES={
 'Tree_S1':('b_ml_v2','s1','forecasts.csv','w_','replay_s1','B_style_s1'),
 'Kalman_exp':('v14_adaptive_timing','K_q_exp','weights.csv','w_','cap10/replay_K_q_exp','B_style_K_q_exp'),
 'Kalman_fixed':('v14_adaptive_timing','K_q','weights.csv','w_','cap10/replay_K_q','B_style_K_q'),
 'Kalman_trend':('v14_adaptive_timing','K_trend_q','weights.csv','w_','cap10/replay_K_trend_q','B_style_K_trend_q'),
 'FFN_q':('v9_groups','ffn_all','weights.csv','w_all_','replay_ffn_all','G_ffn_all'),
 'FFN_F6':('v6_ffn','f6','weights.csv','w_','replay_f6','B_style_f6'),
 'FFN_F6M':('v6_ffn','f6m','weights.csv','w_','replay_f6m','B_style_f6m')}


def model_paths(model,market):
 folder,tag,weights,prefix,replay,policy=SOURCES[model];base=ROOT/'runs'/folder
 return base/tag/weights,base/tag/market/('g.parquet' if model=='FFN_q' else 'g_style.parquet'),base/replay/market,policy,prefix


def input_paths(market):
 cache=m.r.c.OUT/'cache'/market
 paths=[Path(__file__),HERE/'quarter_models_protocol.json',HERE/'mechanism_replay.py',HERE/'research.py',m.r.c.HERE/'research_engine.py',
   ROOT/'src/factor_repair/execution.py',ROOT/'configs/unified_benchmark.json',
   *[cache/k for k in ['manifest.json','frame.parquet','ranks.npy','tilts.npy']],
   ROOT/'runs/v5_long/m6_q/weights.csv',ROOT/f'runs/unified_six_markets/{market}/base_operations.csv',
   m.OUT/market/'daily.parquet',m.OUT/market/'factor_daily.parquet',m.OUT/market/'manifest.json',
   *[ROOT/f'runs/{d}/{kind}/{market}.parquet' for d in ['b_ml_v2','v5_long'] for kind in ['raw','shadow']]]
 for model in MODELS:
  w,g,replay,_,_=model_paths(model,market);paths.extend([w,g,replay/'daily.csv',replay/'factor_quarterly.csv',replay/'protocol.json'])
 return paths


def align_saved_g(frame,path,column):
 z=pd.read_parquet(path).set_index(['date','asset'])[column]
 out=z.reindex(pd.MultiIndex.from_frame(frame[['date','asset']])).fillna(0).to_numpy(float)
 assert np.isfinite(out).all();return out


def prepare(market,frame,dates):
 style6,_=m.r.c.v18.load_style(frame,market)
 raw=pd.read_parquet(ROOT/f'runs/b_ml_v2/raw/{market}.parquet',columns=['date','asset','liq1','vol1']).set_index(['date','asset'])
 short=raw.reindex(pd.MultiIndex.from_frame(frame[['date','asset']])).fillna(0).to_numpy(float)
 style=np.column_stack([short[:,0],style6[:,:3],short[:,1],style6[:,3:]])
 pol={};native={};refs={};factor_refs={}
 for model in [*MODELS,'M6_q']:
  if model=='M6_q':wpath=ROOT/'runs/v5_long/m6_q/weights.csv';prefix='w_'
  else:wpath,gpath,replay,policy,prefix=model_paths(model,market)
  cols=pd.read_csv(wpath,nrows=0).columns;cols=['market','date']+[prefix+d for d in DIMS if prefix+d in cols]
  w=pd.read_csv(wpath,usecols=cols,parse_dates=['date']);w=w[w.market==market].set_index('date').drop(columns='market').sort_index()
  w=w.reindex(dates,method='ffill').fillna(0);arr=np.zeros((len(dates),8))
  for j,d in enumerate(DIMS):
   if prefix+d in w:arr[:,j]=w[prefix+d]
  pol[model]=m.r.effective(arr)
  if model!='M6_q':
   native[model]=align_saved_g(frame,gpath,'g_all' if model=='FFN_q' else 'g_style')
   ref=pd.read_csv(replay/'daily.csv',parse_dates=['date']);ref=ref[ref.policy==policy].set_index('date').reindex(dates)
   assert np.isfinite(ref[m.r.CHECK].to_numpy()).all(),model
   refs[model]=ref[m.r.CHECK].to_numpy()
   fq=pd.read_csv(replay/'factor_quarterly.csv');factor_refs[model]=fq[fq.policy==policy]
 choices=pd.read_csv(ROOT/f'runs/unified_six_markets/{market}/base_operations.csv').set_index('quarter').candidate
 pol['B']=np.zeros((len(dates),8));mapper={'liquidity_high_soft':(2,1),'liquidity_low_soft':(2,-1),'volatility_high_soft':(6,1),'volatility_low_soft':(6,-1)}
 for q in dates.to_period('Q').unique():
  c=choices.get(str(q),'original')
  if c in mapper:j,s=mapper[c];pol['B'][dates.to_period('Q')==q,j]=s
 for model in FAMILY:
  for family,sl in [('liq',slice(0,4)),('vol',slice(4,8))]:
   z=np.zeros_like(pol[model]);z[:,sl]=pol[model][:,sl];pol[model+'_'+family]=z
 for model in PRIMARY:
  pol[model+'_G6']=m.matched_strength(pol[model],abs(pol['M6_q']).sum(axis=1))
 for model in ['Kalman_exp','FFN_q']:
  # sign(0)=0: no direction means no active coefficient in a sign-swap control.
  pol[model+'_ownsign_M6abs']=np.sign(pol[model])*abs(pol['M6_q'])
  pol[model+'_M6sign_ownabs']=np.sign(pol['M6_q'])*abs(pol[model])
 pol['Tree_S1_quarter']=m.r.hold(dates,pol['Tree_S1'])
 for k,v in pol.items():assert np.isfinite(v).all() and abs(v).sum(axis=1).max()<=1+1e-12,k
 sh=pd.concat([pd.read_parquet(ROOT/f'runs/{d}/shadow/{market}.parquet') for d in ['b_ml_v2','v5_long']])
 wide=sh.pivot(index='date',columns='candidate',values='net_return').reindex(dates)
 spread=pd.DataFrame({d:wide[d+'_high']-wide[d+'_low'] for d in DIMS})
 return style,pol,native,refs,factor_refs,spread


def run(market,resume=False):
 started=time.monotonic();dest=OUT/market;dest.mkdir(parents=True,exist_ok=True)
 sources={str(p.relative_to(ROOT)):m.r.c.sha(p) for p in input_paths(market)};mp=dest/'manifest.json'
 if resume and mp.exists():
  old=json.loads(mp.read_text())
  if old['sources']==sources and all(m.r.c.sha(dest/k)==v for k,v in old['outputs'].items()):print(market,'verified complete',flush=True);return
 cache=m.r.c.OUT/'cache'/market;meta=json.loads((cache/'manifest.json').read_text())
 assert meta['sources']['native_inputs']==m.r.c.v18.fingerprint(m.r.c.PLAN,market)
 for k in ['frame.parquet','ranks.npy','tilts.npy']:assert m.r.c.sha(cache/k)==meta['outputs'][k]
 frame=pd.read_parquet(cache/'frame.parquet');data=m.r.execution_arrays(frame);dates=data['dates'];assets=np.array(data['assets'])
 nf=len(meta['factor_names']);na=len(assets);nt=len(dates);nm=len(METHODS);assert nf==41
 style,pol,saved,refs,frefs,spread=prepare(market,frame,dates)
 pd.concat([pd.DataFrame(v,index=dates,columns=DIMS).rename_axis('date').reset_index().assign(method=k) for k,v in pol.items()]).to_parquet(dest/'policies.parquet',index=False)
 spread.to_parquet(dest/'shadow_spreads.parquet')
 cfg=m.r.c.v18.study.configuration(m.r.c.PLAN,market);assert cfg.n_drop==int(np.ceil(cfg.topk*.1))
 ranks=np.load(cache/'ranks.npy',mmap_mode='r');native=np.load(cache/'tilts.npy',mmap_mode='r')
 baseline=pd.read_parquet(m.OUT/market/'daily.parquet');bf=pd.read_parquet(m.OUT/market/'factor_daily.parquet')
 for k in BASE:
  refs[k]=baseline[baseline.method==k].set_index('date').loc[dates,m.r.CHECK].to_numpy()
 accounts=m.r.Account(nm*nf,na,cfg);daily=np.zeros((nt,nm,len(m.r.COLUMNS)));fd=np.zeros((nt,nm,nf))
 errors={k:0. for k in NATIVE};gerrors={k:0. for k in MODELS};caperr=brancherr=pnlerr=factorerr=0.
 bounds=np.r_[np.flatnonzero(np.r_[True,data['ti'][1:]!=data['ti'][:-1]]),len(frame)]
 comparisons=[(k,ref) for k in PRIMARY for ref in BASE]
 pnlrows=[];stockrows=[];diag=[];signalrows=[]
 print(market,'START',nm,'accounts x',nf,'factors',flush=True)
 for t,date in enumerate(dates):
  lo,hi=bounds[t:t+2];eligible=np.flatnonzero(data['eligible'][t]);rowassets=data['ai'][lo:hi]
  lookup={int(a):i for i,a in enumerate(rowassets)};local=np.array([lookup[int(a)] for a in eligible])
  base=np.asarray(ranks[:,lo:hi])[:,local];x=style[lo:hi][local]
  gs={'A':np.zeros(len(eligible)),'B':np.asarray(native[0,lo:hi])[local],'M6_q':np.asarray(native[1,lo:hi])[local]}
  for k in MODELS:
   gs[k]=saved[k][lo:hi][local];gerrors[k]=max(gerrors[k],float(abs(gs[k]-x@pol[k][t]).max(initial=0)))
  for k in METHODS:
   if k in gs or '_from_' in k:continue
   if k in ['B_liq','B_vol']:
    gs[k]=gs['B'] if abs(pol[k][t]).sum()>0 else np.zeros(len(eligible))
   else:gs[k]=(x@pol[k][t]).astype(np.float32).astype(float)
  first=t==0 or date.to_period('Q')!=dates[t-1].to_period('Q')
  if first:
   accum={pair:{'stock':np.zeros(na),'group':np.zeros(5),'action':np.zeros(4),'fee':0.,'growth':1.} for pair in comparisons}
  for k in PRIMARY:
   for ref in ['B','M6_q']:
    key=k+'_from_'+ref;gs[key]=gs[k]
    if first:
     sl=slice(IDX[key]*nf,(IDX[key]+1)*nf);sr=slice(IDX[ref]*nf,(IDX[ref]+1)*nf)
     accounts.holdings[sl]=accounts.holdings[sr];accounts.cash[sl]=accounts.cash[sr]
     brancherr=max(brancherr,float(abs(accounts.holdings[sl]-accounts.holdings[sr]).max()),float(abs(accounts.cash[sl]-accounts.cash[sr]).max()))
  ranking=m.r.Ranking(np.concatenate([base*(1+.5*gs[k]) for k in METHODS]),eligible,na,cfg.topk)
  nav=accounts.cash+accounts.holdings.sum(axis=1)
  fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
  values,planned=accounts.step(ranking,fields);caperr=max(caperr,int(planned.max()-cfg.n_drop))
  values=values.reshape(nm,nf,len(m.r.COLUMNS));means=values.mean(axis=1);daily[t]=means;fd[t]=values[:,:,0]
  for k in NATIVE:errors[k]=max(errors[k],float(abs(means[IDX[k],[m.r.COLUMNS.index(c) for c in m.r.CHECK]]-refs[k][t]).max()))
  ret=fields['mark_return'];assert ret.min()>-1
  post={};dense=np.zeros((na,8));dense[rowassets]=style[lo:hi]
  groups=np.where(data['eligible'][t],(dense[:,2]>=0).astype(int)*2+(dense[:,6]>=0).astype(int),4)
  for k in [*BASE,*PRIMARY]:
   sl=slice(IDX[k]*nf,(IDX[k]+1)*nf);positions=accounts.holdings[sl]/(1+ret)[None,:]/nav[sl,None];post[k]=positions.mean(axis=0)
   if k!='A':
    targets=ranking.order[sl,:cfg.topk]
    track=np.take_along_axis(positions,targets,axis=1).sum(axis=1)/np.maximum(positions.sum(axis=1),1e-15)
    targetexp=dense[targets].mean(axis=(0,1));heldexp=post[k]@dense
    row={'date':date,'method':k,'strength':abs(pol[k][t]).sum(),'tilt_sd':float(np.std(gs[k])),
     'target_held_fraction':float(track.mean()),'coefficient_change':float(abs(pol[k][t]-pol[k][t-1]).sum()) if t else 0.,
     'target_overlap_M6':float(np.mean([len(set(targets[j])&set(ranking.order[IDX['M6_q']*nf+j,:cfg.topk]))/cfg.topk for j in range(nf)]))}
    row.update({'held_'+d:heldexp[j] for j,d in enumerate(DIMS)});row.update({'target_'+d:targetexp[j] for j,d in enumerate(DIMS)});diag.append(row)
  for k,ref in comparisons:
   dw=post[k]-post[ref];pnl=dw*ret;fee=means[IDX[k],4]-means[IDX[ref],4];netdiff=means[IDX[k],0]-means[IDX[ref],0]
   pnlerr=max(pnlerr,float(abs(pnl.sum()-fee-netdiff)))
   c=accum[(k,ref)];b=1+means[IDX[ref],0];g=c['growth'];c['stock']=b*c['stock']+g*pnl
   c['group']=b*c['group']+g*np.bincount(groups,weights=pnl,minlength=5)
   act=np.select([(dw>0)&(ret>0),(dw<0)&(ret<0),(dw>0)&(ret<0),(dw<0)&(ret>0)],[0,1,2,3],default=0)
   c['action']=b*c['action']+g*np.bincount(act,weights=pnl,minlength=4);c['fee']=b*c['fee']-g*fee;c['growth']*=1+means[IDX[k],0]
  last=t==nt-1 or date.to_period('Q')!=dates[t+1].to_period('Q')
  if last:
   q=str(date.to_period('Q'))
   for (k,ref),c in accum.items():
    for kind in ['group','action']:
     for j,v in enumerate(c[kind]):pnlrows.append({'quarter':q,'method':k,'reference':ref,'kind':kind,'component':str(j),'contribution_pp':v*100})
    pnlrows.append({'quarter':q,'method':k,'reference':ref,'kind':'fee','component':'fees','contribution_pp':c['fee']*100})
    keep=abs(c['stock'])>1e-15
    stockrows.append(pd.DataFrame({'quarter':q,'method':k,'reference':ref,'asset':assets[keep],'contribution_pp':c['stock'][keep]*100}))
  if t%400==0:print(market,str(date.date()),f'{time.monotonic()-started:.0f}s',flush=True)
 assert max(errors.values())<2e-11,errors
 assert max(gerrors.values())<2e-7,gerrors
 assert pnlerr<2e-12 and caperr==brancherr==0,(pnlerr,caperr,brancherr)
 for k in BASE:
  old=bf[bf.method==k].set_index('date')[meta['factor_names']].loc[dates].to_numpy();factorerr=max(factorerr,float(abs(old-fd[:,IDX[k]]).max()))
 factorqerrors={}
 for k in MODELS:
  fq=(1+pd.DataFrame(fd[:,IDX[k]],index=dates,columns=meta['factor_names'])).groupby(dates.to_period('Q').astype(str)).prod()-1
  ref=frefs[k].pivot(index='quarter',columns='factor',values='return').reindex(index=fq.index,columns=fq.columns)
  factorqerrors[k]=float(abs(fq-ref).max().max());assert factorqerrors[k]<2e-11,(market,k,factorqerrors[k])
 assert factorerr<2e-11
 for name,arr,cols in [('daily',daily,m.r.COLUMNS),('factor_daily',fd,meta['factor_names'])]:
  z=pd.DataFrame(arr.reshape(-1,len(cols)),columns=cols);z.insert(0,'method',np.tile(METHODS,nt));z.insert(0,'date',np.repeat(dates,nm));z.to_parquet(dest/(name+'.parquet'),index=False)
 pd.DataFrame(diag).to_parquet(dest/'diagnostics.parquet',index=False)
 pd.DataFrame(pnlrows).to_parquet(dest/'quarter_pnl.parquet',index=False)
 pd.concat(stockrows,ignore_index=True).to_parquet(dest/'quarter_stock_pnl.parquet',index=False)
 outputs={p.name:m.r.c.sha(p) for p in dest.iterdir() if p.suffix=='.parquet'}
 mp.write_text(json.dumps({'status':'complete','market':market,'sources':sources,'outputs':outputs,'methods':METHODS,'primary':PRIMARY,
  'factor_names':meta['factor_names'],'daily_validation':errors,'factor_quarter_validation':factorqerrors,'baseline_factor_daily_error':factorerr,
  'coefficient_tilt_validation':gerrors,'daily_pnl_identity_error':pnlerr,'max_exit_excess':caperr,'quarter_start_state_error':brancherr,
  'seconds':time.monotonic()-started},indent=2)+'\n')
 print(market,'COMPLETE',f'{time.monotonic()-started:.0f}s','daily error',max(errors.values()),flush=True)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--markets',nargs='+',default=P['markets']);p.add_argument('--workers',type=int,default=2);p.add_argument('--resume',action='store_true');args=p.parse_args()
 if args.workers==1:
  for market in args.markets:run(market,args.resume)
 else:
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
   jobs=[pool.submit(run,k,args.resume) for k in args.markets]
   for job in jobs:job.result()
