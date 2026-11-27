#!/usr/bin/env python3
"""Exact monthly bridges,paired uncertainty,and realized-holdings profit attribution."""
from __future__ import annotations
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import mechanism_replay as m

OUT=m.HERE/'results/mechanism';TOL=1e-10
PERIODS=['common46','all_complete','early','middle','2025Q3','late','through2025','without2025Q3']
BRIDGE=['B','B_ramp','B_cont','B_shadow_cont','M2_Awinner','M2_raw_winner','M2_scaled_winner_full','M2_winner','M2_q']
CONTRASTS=['M6_minus_B','M2_minus_B','extra_windows','phi5','phi60','mix6','shape_B','contrast_B']


def month_returns(d,market):
    out=(1+d).groupby(d.index.to_period('M')).prod()-1
    start=pd.Timestamp(m.r.c.PLAN['markets'][market]['start'])
    return out[(out.index.start_time>=start)&(out.index.end_time.normalize()<=pd.Timestamp('2026-04-30'))]


def mask(index,period):
    if period=='common46':return (index>='2022-07')&(index<='2026-04')
    if period=='all_complete':return np.ones(len(index),bool)
    if period=='early':return index<'2022-07'
    if period=='middle':return (index>='2022-07')&(index<'2025-07')
    if period=='2025Q3':return (index>='2025-07')&(index<='2025-09')
    if period=='late':return index>='2025-10'
    if period=='through2025':return (index>='2022-07')&(index<'2026-01')
    if period=='without2025Q3':return (index>='2022-07')&~((index>='2025-07')&(index<='2025-09'))
    raise ValueError(period)


def additions(x,suffix=''):
    base=x['M2_q'+suffix];five=x['W5_20'+suffix];sixty=x['W20_60'+suffix];full=x.M6_q
    return pd.DataFrame({'phi5':.5*((five-base)+(full-sixty)),
        'phi60':.5*((sixty-base)+(full-five)),'interaction':full-five-sixty+base,
        'extra_windows':full-base},index=x.index)


def effects(x):
    a=additions(x)
    return pd.DataFrame({'M6_minus_B':x.M6_q-x.B,'M2_minus_B':x.M2_q-x.B,
        'extra_windows':a.extra_windows,'phi5':a.phi5,'phi60':a.phi60,
        'mix6':x.M6_q-x.M6_winner,'shape_B':x.B_ramp-x.B,'contrast_B':x.B_cont-x.B_ramp})


def bootstrap(common):
    keys=[(market,key) for market in m.P['markets'] for key in CONTRASTS]
    delta=np.column_stack([effects(common[market])[key].to_numpy()*100 for market,key in keys])
    assert delta.shape==(46,48)
    pooled=np.stack([effects(common[market])[CONTRASTS].to_numpy()*100 for market in m.P['markets']]).mean(axis=0)
    rows=[]
    for block in [3,6]:
        rng=np.random.default_rng(20261111+block);draws=50000
        starts=rng.integers(46,size=(draws,int(np.ceil(46/block))))
        ix=((starts[:,:,None]+np.arange(block))%46).reshape(draws,-1)[:,:46]
        counts=np.zeros((draws,46));np.add.at(counts,(np.arange(draws)[:,None],ix),1/46)
        for matrix,labels,family in [(delta,keys,48),(pooled,[('equal_market_mean',k) for k in CONTRASTS],8)]:
            draws_=counts@matrix;limits=np.quantile(draws_,[.025,.975,.025/family,1-.025/family],axis=0)
            for j,(market,key) in enumerate(labels):
                rows.append({'market':market,'contrast':key,'block_months':block,
                    'mean_pp':matrix[:,j].mean(),'ci_low':limits[0,j],'ci_high':limits[1,j],
                    'sim_low':limits[2,j],'sim_high':limits[3,j],'family_size':family})
    return pd.DataFrame(rows)


def pnl_attribution(market,folder,daily):
    stocks=pd.read_parquet(folder/'stock_contributions.parquet')
    fees=pd.read_parquet(folder/'fee_contributions.parquet').set_index('date')
    links=[]
    for month,d in daily.groupby(daily.index.to_period('M')):
        a,b=d.M6_q.to_numpy(),d.B.to_numpy()
        before=np.r_[1.,np.cumprod(1+a)[:-1]]
        after=np.r_[np.cumprod((1+b)[::-1])[::-1][1:],1.]
        links.append(pd.Series(before*after,index=d.index,name='link'))
    link=pd.concat(links)
    stocks['linked']=stocks.delta_pnl*stocks.date.map(link)
    stocks['action']=np.select([(stocks.delta_weight>0)&(stocks.mark_return>0),
        (stocks.delta_weight<0)&(stocks.mark_return<0),(stocks.delta_weight>0)&(stocks.mark_return<0),
        (stocks.delta_weight<0)&(stocks.mark_return>0)],
        ['more_rising','less_falling','more_falling','less_rising'],default='zero')
    fees['linked']=-fees.fee_difference*link
    actual=stocks.groupby(stocks.date.dt.to_period('M')).linked.sum()+fees.groupby(fees.index.to_period('M')).linked.sum()
    target=(1+daily.M6_q).groupby(daily.index.to_period('M')).prod()-(1+daily.B).groupby(daily.index.to_period('M')).prod()
    error=float(abs(actual-target).max());assert error<2e-12,error
    groups=[];names=[];quality=[];actions=[]
    validmonths=month_returns(daily,market).index
    stockmonth=stocks.date.dt.to_period('M');feemonth=fees.index.to_period('M')
    for period in PERIODS:
        months=validmonths[mask(validmonths,period)];n=len(months)
        if not n:continue
        x=stocks[stockmonth.isin(months)];f=fees[feemonth.isin(months)]
        for group,part in x.groupby('group'):
            groups.append({'market':market,'period':period,'group':str(group),'mean_month_pp':part.linked.sum()/n*100})
        groups.append({'market':market,'period':period,'group':'fees','mean_month_pp':f.linked.sum()/n*100})
        for action,part in x.groupby('action'):
            actions.append({'market':market,'period':period,'action':action,'mean_month_pp':part.linked.sum()/n*100})
        assets=x.groupby('asset').linked.sum()/n*100
        for asset,v in assets.items():names.append({'market':market,'period':period,'asset':asset,'mean_month_pp':v})
        total=target.reindex(months).mean()*100;positive=assets[assets>0].sort_values(ascending=False)
        extreme=x.mark_return.abs()>.5
        quality.append({'market':market,'period':period,'total_mean_pp':total,
            'top1_positive_pp':float(positive.iloc[0]) if len(positive) else 0.,
            'top5_positive_pp':float(positive.head(5).sum()),'sum_positive_stock_pp':float(positive.sum()),
            'top5_positive_share':float(positive.head(5).sum()/positive.sum()) if positive.sum()>0 else np.nan,
            'extreme_stock_mean_pp':float(x.loc[extreme,'linked'].sum()/n*100),
            'extreme_stock_rows_held':int(((x.loc[extreme,'B_weight']+x.loc[extreme,'M6_weight'])>1e-12).sum()),
            'absolute_extreme_stock_mean_pp':float(x.loc[extreme,'linked'].abs().sum()/n*100)})
    return groups,names,quality,actions,error


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary=[];perf=[];bridge=[];window=[];factor=[];concentration=[];branches=[];all_month=[]
    exposure=[];pnl=[];stock=[];quality=[];signal=[];policy=[];inputs={};common={};factorial=[];actions=[]
    pnlerror=0.;maxbase=0.
    for market in m.P['markets']:
        folder=m.OUT/market;manifest=json.loads((folder/'manifest.json').read_text())
        expected={str(p.relative_to(m.ROOT)):m.r.c.sha(p) for p in m.paths(market)}
        replay_key=str(Path(m.__file__).relative_to(m.ROOT))
        for key,value in manifest['sources'].items():
            if key==replay_key and value!=expected[key]:
                # Preserve the actual source used by completed replays. The only accepted
                # change is handling an empty outlier-export table (STAR50),after trading.
                archive=m.OUT/'source_versions'/f'{value}.py'
                assert m.r.c.sha(archive)==value
                old="pd.concat(extremes,ignore_index=True).to_csv(dest/'extreme_returns.csv',index=False)"
                new="(pd.concat(extremes,ignore_index=True) if extremes else pd.DataFrame(columns=['date','asset','return','eligible','B_weight','M6_weight','delta_pnl'])).to_csv(dest/'extreme_returns.csv',index=False)"
                assert archive.read_text().replace(old,new)==Path(m.__file__).read_text()
            else:assert expected[key]==value,(market,key)
        assert all(m.r.c.sha(folder/k)==v for k,v in manifest['outputs'].items())
        inputs[market]=m.r.c.sha(folder/'manifest.json')
        maxbase=max(maxbase,manifest['factor_daily_max_error'],manifest['portfolio_daily_max_error'])
        raw=pd.read_parquet(folder/'daily.parquet');f=pd.read_parquet(folder/'factor_daily.parquet')
        daily=raw.pivot(index='date',columns='method',values='net_return')[m.METHODS]
        fd=f.set_index(['date','method'])[manifest['factor_names']].unstack('method').reindex(daily.index)
        for method in m.METHODS:
            np.testing.assert_allclose(fd.xs(method,axis=1,level=1).mean(axis=1),daily[method],atol=1e-15,rtol=0)
        month=month_returns(daily,market);fm=month_returns(fd,market)
        common[market]=month.loc[mask(month.index,'common46')];assert len(common[market])==46
        xx=month.rename_axis('month').reset_index();xx.month=xx.month.astype(str);xx.insert(0,'market',market);all_month.append(xx)
        for period in PERIODS:
            idx=mask(month.index,period);x=month.loc[idx];ff=fm.loc[idx];n=len(x)
            if not n:continue
            for method in m.ORDINARY:
                for reference in ['A','B','M6_q']:
                    if method==reference:continue
                    delta=x[method]-x[reference]
                    df=ff.xs(method,axis=1,level=1)-ff.xs(reference,axis=1,level=1)
                    summary.append({'market':market,'period':period,'method':method,'reference':reference,
                        'n':n,'mean_pp':delta.mean()*100,'median_pp':delta.median()*100,'win_rate':(delta>TOL).mean(),
                        'worst_pp':delta.min()*100,'best_pp':delta.max()*100,'std_pp':delta.std()*100,
                        'factors_positive_mean':int((df.mean()>TOL).sum()),
                        'factors_majority_months':int(((df>TOL).mean()>.5).sum()),
                        'months_majority_factors':float(((df>TOL).mean(axis=1)>.5).mean())})
                    if period=='common46' and method in ['M6_q','M2_q','B_ramp','B_cont','M6_winner','W5_20','W20_60']:
                        for name in df:
                            factor.append({'market':market,'method':method,'reference':reference,'factor':name,
                                'mean_pp':df[name].mean()*100,'win_rate':(df[name]>TOL).mean()})
            # Order-dependent exact bridge with history and strength separated.
            cumulative=np.zeros(n)
            for a,b in zip(BRIDGE[:-1],BRIDGE[1:]):
                val=x[b]-x[a];cumulative+=val.to_numpy()
                bridge.append({'market':market,'period':period,'from':a,'to':b,'mean_pp':val.mean()*100})
            for suffix in ['', '_G']:
                additions_=additions(x,suffix)
                assert abs(additions_.phi5+additions_.phi60-additions_.extra_windows).max()<2e-15
                for key in additions_:
                    window.append({'market':market,'period':period,'normalization':'native' if suffix=='' else 'matched_G',
                        'component':key,'mean_pp':additions_[key].mean()*100})
                # Full3-block Shapley attribution of M6 minus A,not M6 minus B.
                shap={k:np.zeros(n) for k in [5,20,60]}
                for order in itertools.permutations([5,20,60]):
                    prev=x.A.to_numpy();chosen=[]
                    for k in order:
                        chosen.append(k);name=m.subset_name(tuple(sorted(chosen)))
                        if suffix and name!='M6_q':name+=suffix
                        now=x[name].to_numpy();shap[k]+=(now-prev)/6;prev=now
                assert abs(sum(shap.values())-(x.M6_q-x.A).to_numpy()).max()<2e-15
                for k in shap:window.append({'market':market,'period':period,'normalization':'native' if suffix=='' else 'matched_G',
                    'component':'all_windows_phi'+str(k),'mean_pp':shap[k].mean()*100})
            cumulative+=additions(x).extra_windows.to_numpy()
            assert abs(cumulative-(x.M6_q-x.B).to_numpy()).max()<2e-15
            for dim,blend,single in [('two','M2_q','M2_winner'),('six','M6_q','M6_winner')]:
                for shape in ['continuous','binary']:
                    suf='' if shape=='continuous' else '_binary'
                    factorial.append({'market':market,'period':period,'dimensions':dim,'shape':shape,
                        'mix_gain_pp':(x[blend+suf]-x[single+suf]).mean()*100,
                        'mix_minus_B_pp':(x[blend+suf]-x.B).mean()*100,
                        'winner_minus_B_pp':(x[single+suf]-x.B).mean()*100})
            gain=x.M6_q-x.B;sort=gain.sort_values(ascending=False)
            concentration.append({'market':market,'period':period,'mean_pp':gain.mean()*100,
                'without_best_month_pp':sort.iloc[1:].mean()*100,'without_top3_months_pp':sort.iloc[3:].mean()*100 if n>3 else np.nan,
                'best3_share_of_positive_sum':sort.head(3).sum()/gain[gain>0].sum() if (gain>0).any() else np.nan})
        # Full path risk and endpoint returns (ordinary accounts only).
        for period,begin,end in [('full','1900-01-01','2026-05-28'),('throughMar','1900-01-01','2026-03-31'),
                                 ('throughApr','1900-01-01','2026-04-30'),('common46','2022-07-01','2026-04-30')]:
            dd=daily.loc[begin:end]
            for method in m.ORDINARY:
                v=dd[method].to_numpy();nav=np.r_[1.,np.cumprod(1+v)]
                fields=raw[(raw.method==method)&raw.date.between(begin,end)]
                perf.append({'market':market,'period':period,'method':method,'total_return':nav[-1]-1,
                    'max_drawdown':(nav/np.maximum.accumulate(nav)-1).min(),
                    'annual_vol':v.std(ddof=1)*np.sqrt(252),'mean_daily_cost_bp':fields.cost.mean()*10000,
                    'mean_daily_turnover':fields.turnover.mean()})
        # Leave-one-year-out primary effects,not historical strategy selection.
        for year in range(2022,2027):
            x=common[market];x=x[x.index.year!=year]
            for key,col in effects(x).items():
                concentration.append({'market':market,'period':'drop_year_'+str(year),'contrast':key,'mean_pp':col.mean()*100,'n':len(col)})
        qret=(1+daily).groupby(daily.index.to_period('Q')).prod()-1
        qret=qret[(qret.index.start_time>=pd.Timestamp(m.r.c.PLAN['markets'][market]['start']))&
                  (qret.index.end_time.normalize()<=pd.Timestamp('2026-03-31'))]
        for q,row in qret.iterrows():
            for method in m.BRANCHES:
                original=method.removeprefix('branch_')
                branches.append({'market':market,'quarter':str(q),'method':original,
                    'branch_minus_B_pp':(row[method]-row.B)*100,'continuous_minus_B_pp':(row[original]-row.B)*100})
        diag=pd.read_parquet(folder/'diagnostics.parquet')
        diag=diag[diag.date.between('2022-07-01','2026-04-30')]
        dg=diag.groupby('method').mean(numeric_only=True).reset_index();dg.insert(0,'market',market);exposure.append(dg)
        pp=pd.read_parquet(folder/'policies.parquet')
        for name,g in pp[pp.date.between('2022-07-01','2026-04-30')].groupby('method'):
            z=g[m.DIMS].to_numpy();strength=abs(z).sum(axis=1)
            policy.append({'market':market,'method':name,'mean_G':strength.mean(),'zero_fraction':(strength==0).mean(),
                'saturated_fraction':(strength>=1-1e-12).mean(),'active_dimensions':(abs(z)>1e-12).sum(axis=1).mean()})
        pg,ps,pq,pa,pe=pnl_attribution(market,folder,daily)
        pnl.extend(pg);stock.extend(ps);quality.extend(pq);actions.extend(pa);pnlerror=max(pnlerror,pe)
        # Separately diagnose predictive alignment of shadow spreads;not executed M6 returns.
        sh=pd.read_parquet(folder/'shadow_daily.parquet')
        qpol=pp[pp.method=='M6_q'].set_index('date')[m.DIMS].groupby(lambda d:d.to_period('Q')).first()
        for dim in m.DIMS:
            spread=sh[dim+'_high']-sh[dim+'_low']
            future=spread.groupby(spread.index.to_period('Q')).sum(min_count=1)
            pairs=pd.DataFrame({'weight':qpol[dim],'future_spread':future}).reindex(qret.index).dropna()
            pairs=pairs[(pairs.index>='2022Q3')&(pairs.index<='2026Q1')]
            use=pairs.weight.abs()>1e-12
            signal.append({'market':market,'dimension':dim,'quarters':len(pairs),'active_quarters':int(use.sum()),
                'sign_hit_rate':float(((pairs.weight*pairs.future_spread)>0)[use].mean()),
                'spearman':float(spearmanr(pairs.weight,pairs.future_spread).statistic),
                'weighted_shadow_sum_pp_per_quarter':float((pairs.weight*pairs.future_spread).mean()*100)})
        print('Analyzed',market,flush=True)
    tables={'summary':pd.DataFrame(summary),'performance':pd.DataFrame(perf),'bridge':pd.DataFrame(bridge),
        'window_attribution':pd.DataFrame(window),'factor_breadth':pd.DataFrame(factor),
        'concentration':pd.DataFrame(concentration),'quarter_branches':pd.DataFrame(branches),
        'monthly_returns':pd.concat(all_month),'exposure':pd.concat(exposure),'stock_group_pnl':pd.DataFrame(pnl),
        'stock_pnl':pd.DataFrame(stock),'data_quality':pd.DataFrame(quality),'shadow_prediction':pd.DataFrame(signal),
        'weight_diagnostics':pd.DataFrame(policy),'factorial':pd.DataFrame(factorial),'inference':bootstrap(common),
        'action_pnl':pd.DataFrame(actions)}
    for name,table in tables.items():table.to_csv(OUT/(name+'.csv'),index=False)
    audit={'script_sha256':m.r.c.sha(Path(__file__)),'protocol_sha256':m.r.c.sha(m.HERE/'mechanism_protocol.json'),
        'replay_manifests':inputs,'baseline_max_error':maxbase,'monthly_pnl_link_error':pnlerror,
        'ordinary_methods':len(m.ORDINARY),'quarterly_branches':len(m.BRANCHES),
        'outputs':{name+'.csv':m.r.c.sha(OUT/(name+'.csv')) for name in tables}}
    (OUT/'analysis_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(tables['window_attribution'].query('period=="common46" and normalization=="native"').pivot(index='component',columns='market',values='mean_pp').round(4).to_string())
    print(tables['bridge'].query('period=="common46"').pivot(index='to',columns='market',values='mean_pp').round(4).to_string())
    print('Saved',OUT)


if __name__=='__main__':main()
