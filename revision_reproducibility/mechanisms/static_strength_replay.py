"""Revision follow-up: dynamic versus frozen directions at a fixed coefficient L1 budget.

Source repository is read-only. All policies clone native M6 holdings once at activation.
No parameter search: the one budget is L1=1 and the one score amplitude is lambda=0.5.
This is an explanatory, retrospective follow-up on reused history.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('QUANTALEPH_ROOT', Path(__file__).resolve().parents[2]))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'possible_dir/m6_explained'))
import mechanism_replay as m

METHODS = ['M6_native', 'M6_dynamic_L1', 'M6_static_L1', 'M2_dynamic_L1', 'M2_static_L1']
ACTIVATION = pd.Timestamp('2022-07-01')
END = pd.Timestamp('2026-04-30')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def unit(w):
    w=np.asarray(w,float)
    den=abs(w).sum(axis=-1,keepdims=True)
    return np.divide(w,den,out=np.zeros_like(w),where=den>0)

def run(market):
    started=time.monotonic()
    out=HERE/market
    out.mkdir(exist_ok=True)
    cache=m.r.c.OUT/'cache'/market
    meta=json.loads((cache/'manifest.json').read_text())
    paths=[Path(__file__),HERE/'static_strength_protocol.json',cache/'manifest.json',
           *[cache/k for k in ['frame.parquet','ranks.npy','tilts.npy']],
           ROOT/'runs/v5_long/m6_q/weights.csv',m.OUT/market/'daily.parquet',
           m.r.c.HERE/'research_engine.py',ROOT/'possible_dir/m6_explained/research.py',
           ROOT/'src/factor_repair/execution.py',ROOT/'configs/unified_benchmark.json']
    sources={str(p):sha(p) for p in paths}
    for name in ['frame.parquet','ranks.npy','tilts.npy']:
        assert sources[str(cache/name)]==meta['outputs'][name]
    frame=pd.read_parquet(cache/'frame.parquet')
    data=m.r.execution_arrays(frame)
    dates=data['dates']; na=len(data['assets']); nf=len(meta['factor_names'])
    assert nf==41
    ranks=np.load(cache/'ranks.npy',mmap_mode='r')
    native=np.load(cache/'tilts.npy',mmap_mode='r')
    style,saved=m.r.c.v18.load_style(frame,market)
    np.testing.assert_array_equal(saved,native[1])
    tab=pd.read_csv(ROOT/'runs/v5_long/m6_q/weights.csv',parse_dates=['date'])
    tab=tab[tab.market==market].set_index('date').sort_index()
    raw=tab[['w_'+d for d in m.DIMS]].to_numpy()
    raw2=np.zeros_like(raw);raw2[:,[1,4]]=raw[:,[1,4]]
    pre=tab.online.to_numpy(bool)&(tab.index<ACTIVATION)
    assert pre.any()
    static6=unit(m.r.effective(raw)[pre].mean(axis=0))
    static2=unit(m.r.effective(raw2)[pre].mean(axis=0))
    assert np.isclose(abs(static6).sum(),1) and np.isclose(abs(static2).sum(),1)
    raw_lookup={name:pd.DataFrame(v,index=tab.index).loc[dates].to_numpy() for name,v in {
        'M6_dynamic_L1':unit(raw),
        'M6_static_L1':np.broadcast_to(static6,raw.shape),
        'M2_dynamic_L1':unit(raw2),
        'M2_static_L1':np.broadcast_to(static2,raw.shape)}.items()}
    weights_audit={name:{'active_min_l1':float(abs(v[dates>=ACTIVATION]).sum(axis=1).min()),
                         'active_max_l1':float(abs(v[dates>=ACTIVATION]).sum(axis=1).max()),
                         'active_zero_days':int((abs(v[dates>=ACTIVATION]).sum(axis=1)==0).sum())}
                   for name,v in raw_lookup.items()}
    assert all(v['active_zero_days']==0 for v in weights_audit.values()),weights_audit
    cfg=m.r.c.v18.study.configuration(m.r.c.PLAN,market)
    ref=pd.read_parquet(m.OUT/market/'daily.parquet',filters=[('method','==','M6_q')]).set_index('date')
    warm=m.r.Account(nf,na,cfg)
    account=None
    records=[]; factor_records=[]; max_error=0.; max_exit=0; clone_error=0.
    bounds=np.r_[np.flatnonzero(np.r_[True,data['ti'][1:]!=data['ti'][:-1]]),len(frame)]
    for t,date in enumerate(dates):
        if date>END:break
        lo,hi=bounds[t:t+2]
        eligible=np.flatnonzero(data['eligible'][t])
        lookup={int(a):j for j,a in enumerate(data['ai'][lo:hi])}
        local=np.array([lookup[int(a)] for a in eligible])
        base=np.asarray(ranks[:,lo:hi])[:,local]
        x=style[lo:hi][local]
        gm=np.asarray(native[1,lo:hi])[local]
        if date>=ACTIVATION and account is None:
            account=m.r.Account(len(METHODS)*nf,na,cfg)
            account.holdings[:]=np.tile(warm.holdings,(len(METHODS),1))
            account.cash[:]=np.tile(warm.cash,len(METHODS))
            clone_error=float(max(abs(account.holdings[:nf]-warm.holdings).max(),abs(account.cash[:nf]-warm.cash).max()))
        if account is None:
            use=warm; current=['M6_native']; scores=base*(1+.5*gm)
        else:
            use=account;current=METHODS
            gs={'M6_native':gm}
            for name,v in raw_lookup.items():
                gs[name]=(x@v[t]).astype(np.float32).astype(float)
            scores=np.concatenate([base*(1+.5*gs[name]) for name in current])
        ranking=m.r.Ranking(scores,eligible,na,cfg.topk)
        fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        values,planned=use.step(ranking,fields)
        max_exit=max(max_exit,int(planned.max()-cfg.n_drop))
        values=values.reshape(len(current),nf,len(m.r.COLUMNS))
        means=values.mean(axis=1)
        max_error=max(max_error,float(abs(means[0,:5]-ref.loc[date,m.r.COLUMNS[:5]].to_numpy(float)).max()))
        if account is not None:
            for j,name in enumerate(current):
                records.append({'date':date,'method':name,**dict(zip(m.r.COLUMNS,means[j]))})
                factor_records.append({'date':date,'method':name,**dict(zip(meta['factor_names'],values[j,:,0]))})
        if t%504==0:
            print(market,date.date(),f'{time.monotonic()-started:.1f}s',flush=True)
    assert clone_error==0 and max_exit==0 and max_error<2e-11,(market,max_error,max_exit,clone_error)
    pd.DataFrame(records).to_parquet(out/'daily.parquet',index=False)
    pd.DataFrame(factor_records).to_parquet(out/'factor_daily.parquet',index=False)
    coeff={name:pd.DataFrame(v,index=dates,columns=m.DIMS).loc[ACTIVATION:END].reset_index(names='date').assign(method=name)
           for name,v in raw_lookup.items()}
    pd.concat(coeff.values(),ignore_index=True).to_csv(out/'coefficients.csv',index=False)
    audit={'sources':sources,'market':market,'methods':METHODS,'activation':str(ACTIVATION.date()),
           'last_order':str(END.date()),'init':'All methods clone native M6 before activation order.',
           'static_training_first':str(tab.index[pre][0].date()),'static_training_last':str(tab.index[pre][-1].date()),
           'static_training_sessions':int(pre.sum()),'static6':static6.tolist(),'static2':static2.tolist(),
           'weight_audit':weights_audit,'native_max_error':max_error,'clone_error':clone_error,
           'maximum_exit_excess':max_exit,'seconds':time.monotonic()-started,
           'outputs':{p.name:sha(p) for p in out.iterdir() if p.suffix in ['.csv','.parquet']}}
    (out/'manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(market,'COMPLETE',round(time.monotonic()-started,1),'seconds',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--markets',nargs='+',default=m.P['markets']);a=p.parse_args()
    for market in a.markets:run(market)
