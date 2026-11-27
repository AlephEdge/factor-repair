#!/usr/bin/env python3
"""Paired nonoverlapping-window evidence and dependence-aware intervals."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import research as r

RESULTS=r.HERE/'results';RESULTS.mkdir(exist_ok=True)
TOL=1e-10


def windows(dates, values, freq):
    grouped=dates.to_period(freq);rows=[];out=[]
    for p in grouped.unique():
        if p.start_time<pd.Timestamp(r.P['activation']) or p.end_time.normalize()>dates[-1]:continue
        rows.append({'label':str(p),'start':p.start_time,'end':p.end_time.normalize()})
        out.append(np.prod(1+values[grouped==p],axis=0)-1)
    return pd.DataFrame(rows),np.array(out)


def masks(meta):
    return {'all':np.ones(len(meta),bool),'pre_2025Q3':(meta.end<'2025-07-01').to_numpy(),
        '2025Q3':((meta.start>='2025-07-01')&(meta.end<='2025-09-30')).to_numpy(),
        'post_2025Q3':(meta.start>='2025-10-01').to_numpy(),
        'excluding_2025Q3':((meta.end<'2025-07-01')|(meta.start>='2025-10-01')).to_numpy(),
        **{str(y):(meta.start.dt.year==y).to_numpy() for y in range(2022,2027)}}


def bootstrap_counts(n, block, draws=100000):
    rng=np.random.default_rng(20261110+block)
    starts=rng.integers(n,size=(draws,int(np.ceil(n/block))))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(draws,-1)[:,:n]
    counts=np.zeros((draws,n),dtype=float)
    np.add.at(counts,(np.arange(draws)[:,None],idx),1/n)
    return counts


def main():
    summaries=[];factors=[];paths=[];breadths=[];perf=[];diagnostics=[];weightstats=[];matrices=[];correlations=[];manifests={};monthly={};monthly_meta=None;feechecks=[];shadowchecks=[]
    for market in r.P['markets']:
        dest=r.OUT/market;manifest=json.loads((dest/'manifest.json').read_text())
        assert all(r.c.sha(dest/k)==v for k,v in manifest['outputs'].items())
        assert manifest['sources']=={str(p.relative_to(r.ROOT)):r.c.sha(p) for p in r.paths(market)}
        manifests[market]=manifest
        d=pd.read_parquet(dest/'daily.parquet');f=pd.read_parquet(dest/'factor_daily.parquet')
        dates=pd.DatetimeIndex(d.date.unique());nf=len(manifest['factor_names']);nm=len(r.METHODS)
        assert list(d.method[:nm])==r.METHODS and list(f.method[:nm])==r.METHODS
        net=f[manifest['factor_names']].to_numpy().reshape(len(dates),nm,nf)
        daily=d.net_return.to_numpy().reshape(len(dates),nm)
        np.testing.assert_allclose(daily,net.mean(axis=2),rtol=0,atol=1e-15)
        values=np.concatenate([daily[:,:,None],net],axis=2)
        # Diagnostic fee add-back on the SAME executed trades; never a frictionless rerun.
        fees=d.cost.to_numpy().reshape(len(dates),nm)
        _,pre_fee=windows(dates,daily+fees,'M')
        _,net_month=windows(dates,daily,'M')
        for method in ['monthly','weekly','daily']:
            j=r.METHODS.index(method)
            feechecks.append({'market':market,'method':method,
                'native_minus_variant_net_monthly_pp':float((net_month[:,2]-net_month[:,j]).mean()*100),
                'native_minus_variant_fee_addback_monthly_pp':float((pre_fee[:,2]-pre_fee[:,j]).mean()*100)})
        for freq in ['M','Q']:
            meta,ret=windows(dates,values,freq)
            assert len(meta)=={'M':46,'Q':15}[freq]
            if freq=='M':
                monthly[market]=ret[:,:,0]
                if monthly_meta is not None:assert meta.equals(monthly_meta)
                monthly_meta=meta
            for j,method in enumerate(r.METHODS):
                for reference in ['A','B','M6_q','both']:
                    if reference==method:continue
                    delta=ret[:,j]-ret[:,r.METHODS.index(reference)] if reference!='both' else np.minimum(ret[:,j]-ret[:,0],ret[:,j]-ret[:,1])
                    win=delta>TOL
                    for period,mask in masks(meta).items():
                        x=delta[mask,0];wf=win[mask,1:]
                        if len(x)==0:continue
                        summaries.append({'market':market,'method':method,'reference':reference,'frequency':freq,'period':period,'n':len(x),
                            'wins':int((x>TOL).sum()),'losses':int((x<-TOL).sum()),'ties':int((abs(x)<=TOL).sum()),
                            'win_rate':float((x>TOL).mean()),'mean_delta_pp':float(x.mean()*100),'median_delta_pp':float(np.median(x)*100),
                            'worst_delta_pp':float(x.min()*100),'best_delta_pp':float(x.max()*100),
                            'factors_winning_majority':int((wf.mean(axis=0)>.5).sum()),
                            'mean_factor_win_fraction':float(wf.mean()),'windows_majority_factors':float((wf.mean(axis=1)>.5).mean())})
                    for i,row in meta.iterrows():
                        paths.append({'market':market,'method':method,'reference':reference,'frequency':freq,'label':row.label,
                            'delta_pp':float(delta[i,0]*100),'factor_win_fraction':float(win[i,1:].mean())})
                    for k,name in enumerate(manifest['factor_names']):
                        factors.append({'market':market,'method':method,'reference':reference,'frequency':freq,'factor':name,
                            'win_rate':float(win[:,k+1].mean()),'mean_delta_pp':float(delta[:,k+1].mean()*100)})
        keep=dates<=pd.Timestamp(r.P['monthly_end']);ds=dates[keep]
        for j,method in enumerate(r.METHODS):
            vals=daily[keep,j];nav=np.r_[1.,np.cumprod(1+vals)]
            sample=d[(d.method==method)&(d.date<=r.P['monthly_end'])]
            perf.append({'market':market,'method':method,'total_net_return':float(nav[-1]-1),
                'cagr':float(nav[-1]**(365.25/((ds[-1]-ds[0]).days+1))-1),
                'annual_vol':float(vals.std(ddof=1)*np.sqrt(252)),
                'max_drawdown':float((nav/np.maximum.accumulate(nav)-1).min()),
                'mean_daily_turnover':float(sample.turnover.mean()),'sum_cost':float(sample.cost.sum()),
                'worst_month':float(monthly[market][:,j].min())})
        diag=pd.read_parquet(dest/'rank_diagnostics.parquet');diag=diag[diag.date<=r.P['monthly_end']]
        for name,g in diag.groupby('factor'):
            diagnostics.append({'market':market,'factor':name,**{k:float(g[k].mean()) for k in ['spearman','ideal_top_overlap','actual_name_overlap','tilt_mean','tilt_sd','tilt_q05','tilt_q95']}})
        corr=pd.read_parquet(dest/'style_correlations.parquet');corr=corr[corr.date<=r.P['monthly_end']]
        correlations.append({'market':market,**{k:float(corr[k].mean()) for k in corr if k!='date'}})
        pol=pd.read_parquet(dest/'policies.parquet');pol=pol[(pol.date>=r.P['activation'])&(pol.date<=r.P['monthly_end'])]
        for name,g in pol.groupby('method'):
            x=g[r.DIMS].to_numpy();l1=abs(x).sum(axis=1)
            row={'market':market,'method':name,'l1_mean':float(l1.mean()),'liq_abs_share':float(abs(x[:,:3]).sum()/max(1e-12,abs(x).sum())),
                'negative_abs_share':float(np.maximum(-x,0).sum()/max(1e-12,abs(x).sum())),
                'weight_l1_change_per_year':float(abs(np.diff(x,axis=0)).sum()*252/len(x)),
                'all_zero_fraction':float((l1==0).mean()),'l1_saturated_fraction':float((l1>=1-1e-12).mean())}
            for k,dim in enumerate(r.DIMS):
                row[dim+'_mean']=float(x[:,k].mean());row[dim+'_negative_fraction']=float((x[:,k]<0).mean())
                sign=np.sign(x[:,k]);row[dim+'_sign_changes']=int(((sign[1:]*sign[:-1])<0).sum())
            weightstats.append(row)
        signal=pd.read_parquet(dest/'signals.parquet')
        native_policy=pol[pol.method=='M6_q'].set_index('date')
        for quarter,g in native_policy.groupby(native_policy.index.to_period('Q')):
            if quarter.end_time.normalize()>pd.Timestamp(r.P['quarterly_end']):continue
            u=g.iloc[0][r.DIMS].to_numpy(float)
            sp=signal.loc[g.index,['spread_'+dim for dim in r.DIMS]].fillna(0).sum().to_numpy(float)
            for k,dim in enumerate(r.DIMS):
                shadowchecks.append({'market':market,'quarter':str(quarter),'dim':dim,'effective_weight':float(u[k]),
                    'realized_spread_sum_pp':float(sp[k]*100),'signed_proxy_pp':float(u[k]*sp[k]*100),
                    'aligned':bool(u[k]*sp[k]>TOL)})
    alternatives=[m for m in r.METHODS if m not in r.BASE]
    keys=[(market,m) for market in r.P['markets'] for m in alternatives]
    delta=np.column_stack([monthly[market][:,r.METHODS.index(m)]-monthly[market][:,2] for market,m in keys])*100
    candidate=np.column_stack([monthly[market][:,r.METHODS.index('shrink25_static')]-monthly[market][:,2] for market in r.P['markets']]).mean(axis=1)*100
    infer=[];primary=[];native_infer=[]
    for block in [3,6]:
        counts=bootstrap_counts(46,block)
        samples=counts@delta
        ci=np.quantile(samples,[.025,.975,.025/len(keys),1-.025/len(keys)],axis=0)
        for j,(market,method) in enumerate(keys):
            infer.append({'market':market,'method':method,'block_months':block,'n':46,'mean_delta_pp':float(delta[:,j].mean()),
                'ci95_low_pp':float(ci[0,j]),'ci95_high_pp':float(ci[1,j]),'family_low_pp':float(ci[2,j]),'family_high_pp':float(ci[3,j]),
                'family_contrasts':len(keys),'bootstrap_positive_fraction':float((samples[:,j]>0).mean())})
        pooled=counts@candidate
        primary.append({'method':'shrink25_static','endpoint':'mean_of_six_market_paired_monthly_differences','block_months':block,
            'mean_delta_pp':float(candidate.mean()),'ci95_low_pp':float(np.quantile(pooled,.025)),
            'ci95_high_pp':float(np.quantile(pooled,.975)),'pooled_month_win_rate':float((candidate>TOL*100).mean()),
            'positive_markets':int(sum(monthly[m][:,r.METHODS.index('shrink25_static')].mean()>monthly[m][:,2].mean() for m in r.P['markets']))})
        for market in r.P['markets']:
            for b,reference in [(0,'A'),(1,'B')]:
                diff=monthly[market][:,2]-monthly[market][:,b];wins=(diff>TOL).astype(float)
                dist=counts@wins;means=counts@(diff*100)
                native_infer.append({'market':market,'reference':reference,'block_months':block,'win_rate':float(wins.mean()),
                    'win_ci95_low':float(np.quantile(dist,.025)),'win_ci95_high':float(np.quantile(dist,.975)),
                    'mean_delta_pp':float(diff.mean()*100),'mean_ci95_low_pp':float(np.quantile(means,.025)),
                    'mean_ci95_high_pp':float(np.quantile(means,.975))})
    tables={'summary':summaries,'factor_summary':factors,'window_paths':paths,'performance':perf,'rank_preservation':diagnostics,
        'weight_diagnostics':weightstats,'style_correlations':correlations,'paired_inference':infer,'improvement_primary':primary,'baseline_inference':native_infer,
        'frequency_fee_addback':feechecks,'quarter_shadow_diagnostics':shadowchecks}
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(RESULTS/(name+'.csv'),index=False)
    # Cross-check our principal baseline win rates against the existing study, without using it for selection.
    prior=pd.read_csv(r.HERE.parent/'v14_adaptive_timing/results/consistency_summary.csv')
    our=pd.DataFrame(summaries);checks=[]
    for market in r.P['markets']:
        for reference in ['A','B','both']:
            a=our[(our.market==market)&(our.method=='M6_q')&(our.reference==reference)&(our.frequency=='M')&(our.period=='all')].iloc[0]
            b=prior[(prior.market==market)&(prior.method=='M6_q')&(prior.reference==reference)&(prior.horizon=='month')&(prior.period=='post2022_07')].iloc[0]
            assert abs(a.win_rate-b.win_rate)<1e-14
            checks.append({'market':market,'reference':reference,'absolute_win_rate_error':float(abs(a.win_rate-b.win_rate))})
    audit={'protocol_sha256':r.c.sha(r.HERE/'protocol.json'),'analysis_script_sha256':r.c.sha(__file__),
        'library_versions':{'numpy':np.__version__,'pandas':pd.__version__},
        'replay_manifests':{m:r.c.sha(r.OUT/m/'manifest.json') for m in r.P['markets']},
        'primary_window_count':46,'quarter_window_count':15,'bootstrap_draws':100000,'block_lengths':[3,6],
        'bootstrap_seed_rule':'20261110 + block length','simultaneous_contrasts':len(keys),
        'baseline_checks':checks,'output_sha256':{(name+'.csv'):r.c.sha(RESULTS/(name+'.csv')) for name in tables},
        'new_temporal_holdout':False,'candidate_chosen_before_new_replay_outcomes':True,
        'six_markets_independent':False,'forty_one_factors_independent':False}
    (RESULTS/'analysis_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(our[(our.method=='M6_q')&(our.reference.isin(['A','B']))&(our.frequency=='M')&(our.period=='all')][['market','reference','win_rate','mean_delta_pp','factors_winning_majority']].to_string(index=False))
    print(pd.DataFrame(primary).to_string(index=False))


if __name__=='__main__':main()
