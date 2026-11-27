#!/usr/bin/env python3
"""Run each frozen research line sequentially with cap10 continuous accounts."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import study_common as c
from research_engine import Account,Ranking,Streaks,COLUMNS
from factor_repair.execution import execution_arrays


def variants(line,fw):
    if line==1:return ['native'] if fw=='A' else ['native','group_gate','uniform_gate','pooled_gate','static_strength']
    if line==2:return ['native','confirmed','quota_same_day','quota_lag5']
    return ['native','risk_budget','fixed_exposure','fixed50','risk_lag5']


def run(line,market,resume=False):
    began=time.monotonic()
    out,here=c.folders(line)
    dest=out/market
    dest.mkdir(parents=True,exist_ok=True)
    cache=c.OUT/'cache'/market
    metadata=json.loads((cache/'manifest.json').read_text())
    assert metadata['status']=='complete'
    expected={**c.source_fingerprint(market),'prepare':c.sha(c.HERE/'prepare.py')}
    assert metadata['sources']==expected
    key={'cache_manifest':c.sha(cache/'manifest.json'),'runner':c.sha(__file__),
         'engine':c.sha(c.HERE/'research_engine.py'),'protocol':c.sha(c.HERE/'protocol.json'),'line':line}
    manifest=dest/'manifest.json'
    if resume and manifest.exists():
        previous=json.loads(manifest.read_text())
        if previous.get('status')=='complete' and previous.get('sources')==key:
            if all(c.sha(dest/name)==digest for name,digest in previous['outputs'].items()):
                print(f'{c.NAMES[line]}/{market}: source-matching complete replay',flush=True)
                return
    frame=pd.read_parquet(cache/'frame.parquet')
    data=execution_arrays(frame)
    dates,assets=data['dates'],data['assets']
    ranks=np.load(cache/'ranks.npy',mmap_mode='r')
    tilts=np.load(cache/'tilts.npy',mmap_mode='r')
    names=metadata['factor_names']
    cfg=c.v18.study.configuration({**c.PLAN,'daily_drop_fraction_of_holdings':.1},market)
    assert cfg.n_drop==metadata['n_drop'] and cfg.n_drop==int(np.ceil(cfg.topk*.1))
    groups={g:[names.index(f) for f in fs] for g,fs in c.C['groups'].items()}
    map_group={f:g for g,fs in c.C['groups'].items() for f in fs}
    decisions=pd.read_csv(cache/'decisions.csv')
    strength=decisions.set_index(['framework','month','group']).strength
    uniform=pd.read_csv(cache/'uniform.csv',parse_dates=['date']).set_index(['framework','date']).uniform_strength
    risk=pd.read_csv(cache/'risk.csv',parse_dates=['date']).set_index('date')
    native={fw:Account(len(names),len(assets),cfg) for fw in c.C['common']['frameworks']}
    accounts={}
    streak={fw:Streaks(len(names),len(assets)) for fw in native}
    quota_history={fw:[] for fw in native}
    aggregate,by_group,checks=[],[],[]
    activation=pd.Timestamp(c.C['activation_date'])
    active=False
    month_dates={str(m):part.iloc[0] for m,part in pd.Series(dates,index=dates).groupby(dates.to_period('M'))}
    bounds=np.r_[np.flatnonzero(np.r_[True,data['ti'][1:]!=data['ti'][:-1]]),len(frame)]
    assert len(bounds)==len(dates)+1
    reference=c.native_daily(market)
    refs={fw:d.set_index('date').sort_index() for fw,d in reference.groupby('framework')}
    maximum_errors={fw:0. for fw in native}
    print(f'{c.NAMES[line]}/{market}: running cap10, topk={cfg.topk}, n_drop={cfg.n_drop}',flush=True)
    for t,date in enumerate(dates):
        lo,hi=int(bounds[t]),int(bounds[t+1])
        eligible=data['eligible'][t]
        eligible_assets=np.flatnonzero(eligible)
        # Cache rows need not follow lexicographic asset order; stable tie order
        # must match the production executor's sorted global asset identities.
        global_to_row={int(a):i for i,a in enumerate(data['ai'][lo:hi])}
        local=np.array([global_to_row[int(a)] for a in eligible_assets],int)
        base=np.asarray(ranks[:,lo:hi])[:,local]
        g={'A':np.zeros(len(local)), 'B':np.asarray(tilts[0,lo:hi])[local], 'M6_q':np.asarray(tilts[1,lo:hi])[local]}
        fields={name:data[name][t] for name in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        if date>=activation and not active:
            for fw in native:
                for variant in variants(line,fw):
                    if variant!='native':
                        accounts[fw,variant]=native[fw].clone()
                        checks.append({'check':'activation_state_identity','framework':fw,'variant':variant,'error':accounts[fw,variant].state_error(native[fw])})
            active=True
        month=str(date.to_period('M'))
        for fw in native:
            ranking=Ranking(base*(1+.5*g[fw]),eligible_assets,len(assets),cfg.topk)
            if line==2:streak[fw].update(ranking)
            normal,_=native[fw].step(ranking,fields)
            outputs={'native':normal}
            if active:
                if line==1 and fw!='A':
                    group_lambda=np.array([strength.loc[fw,month,map_group[f]] for f in names])
                    strengths={'group_gate':group_lambda, 'uniform_gate':float(uniform.loc[fw,month_dates[month]]),
                               'pooled_gate':float(strength.loc[fw,month,'ALL']),'static_strength':metadata['fixed_strength'][fw]}
                    for variant,lam in strengths.items():
                        lam=np.broadcast_to(np.asarray(lam),(len(names),))
                        ranked=Ranking(base*(1+.5*lam[:,None]*g[fw]),eligible_assets,len(assets),cfg.topk)
                        outputs[variant],_=accounts[fw,variant].step(ranked,fields)
                elif line==2:
                    outputs['confirmed'],q=accounts[fw,'confirmed'].step(ranking,fields,mode='confirmed',streaks=streak[fw],confirmation=c.C['line2']['confirmation_sessions'])
                    outputs['quota_same_day'],_=accounts[fw,'quota_same_day'].step(ranking,fields,quota=q)
                    delayed=quota_history[fw][-5] if len(quota_history[fw])>=5 else np.zeros(len(names),int)
                    outputs['quota_lag5'],_=accounts[fw,'quota_lag5'].step(ranking,fields,quota=delayed)
                    quota_history[fw].append(q.copy())
                elif line==3:
                    budgets={'risk_budget':float(risk.loc[date,'rho']),'fixed_exposure':metadata['fixed_exposure'],
                             'fixed50':.5,'risk_lag5':float(risk.loc[date,'rho_lag5'])}
                    for variant,rho in budgets.items():
                        outputs[variant],_=accounts[fw,variant].step(ranking,fields,rho=rho)
            else:
                for variant in variants(line,fw):outputs[variant]=normal
            for variant,values in outputs.items():
                meta={'date':date,'market':market,'framework':fw,'variant':variant,'active':active}
                aggregate.append({**meta,**dict(zip(COLUMNS,values.mean(axis=0)))})
                if line==1:
                    for group,ix in groups.items():
                        by_group.append({**meta,'group':group,**dict(zip(COLUMNS,values[ix].mean(axis=0)))})
            cols=['net_return','turnover','cost','cash_weight','stale_weight','blocked_buy','blocked_sell']
            actual=normal.mean(axis=0)
            error=float(np.max(abs(np.array([actual[COLUMNS.index(k)] for k in cols])-refs[fw].loc[date,cols].to_numpy(float))))
            maximum_errors[fw]=max(maximum_errors[fw],error)
            assert error<2e-11,(market,fw,date,error)
        if t%252==0:
            print(f'{c.NAMES[line]}/{market}: {date.date()}, {time.monotonic()-began:.0f}s',flush=True)
    daily=pd.DataFrame(aggregate)
    assert not daily.duplicated(['date','framework','variant']).any()
    daily.to_parquet(dest/'daily.parquet',index=False)
    output_names=['daily.parquet','validation.csv']
    if by_group:
        pd.DataFrame(by_group).to_parquet(dest/'groups.parquet',index=False)
        output_names.append('groups.parquet')
    for fw,error in maximum_errors.items():checks.append({'check':'native_daily_all_metrics','framework':fw,'variant':'native','error':error})
    pd.DataFrame(checks).to_csv(dest/'validation.csv',index=False)
    manifest.write_text(json.dumps({'status':'complete','market':market,'line':line,'sources':key,
                                    'outputs':{name:c.sha(dest/name) for name in output_names},
                                    'native_max_error':max(maximum_errors.values()),'days':len(dates),
                                    'topk':cfg.topk,'n_drop':cfg.n_drop,'seconds':time.monotonic()-began},indent=2))
    print(f'{c.NAMES[line]}/{market}: COMPLETE, native error {max(maximum_errors.values()):.2g}, {time.monotonic()-began:.0f}s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--line',type=int,choices=[1,2,3],required=True)
    parser.add_argument('--markets',nargs='+',default=c.MARKETS,choices=c.MARKETS)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    for market in args.markets:run(args.line,market,args.resume)
