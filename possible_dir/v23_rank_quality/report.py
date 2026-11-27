#!/usr/bin/env python3
"""Continuous-account attribution for the three frozen cap10 research lines."""
import argparse
import json
import os
import tempfile
import numpy as np
import pandas as pd
import study_common as c


def metrics(d):
    r=d.net_return.to_numpy(float)
    wealth=np.r_[1.,np.cumprod(1+r)]
    count=len(r)
    tail=np.sort(r)[:max(1,int(np.ceil(.05*count)))]
    rolling=pd.Series(r).rolling(21).apply(lambda x:np.prod(1+x)-1,raw=True)
    return {'days':count,'cagr_pct':100*(wealth[-1]**(252/count)-1),
            'annual_net_arithmetic_pct':25200*r.mean(),'annual_gross_actual_path_pct':25200*(r+d.cost).mean(),
            'annual_cost_pct':25200*d.cost.mean(),'sharpe':np.sqrt(252)*r.mean()/max(np.std(r,ddof=1),1e-15),
            'max_drawdown_pct':-100*np.min(wealth/np.maximum.accumulate(wealth)-1),
            'daily_es5_pct':-100*tail.mean(),'worst21_pct':100*rolling.min(),
            'annual_utility_pct':25200*np.mean(r-c.C['line3']['utility_gamma']*r*r/2),
            'mean_actual_exposure_pct':100*(1-d.cash_weight.mean()),'mean_target_exposure_pct':100*d.target_exposure.mean(),
            'daily_turnover_pct':100*d.turnover.mean(),'daily_planned_exits':d.planned_exits.mean(),
            'daily_completed_exits':d.completed_exits.mean(),'daily_requested_quota':d.requested_quota.mean(),
            'daily_forced_exit_requests':d.forced_exit_requests.mean()}


def bootstrap_indices(n,block=4,reps=3000):
    rng=np.random.default_rng(20261103)
    starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
    return ((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]


def paired_stats(d,column):
    wide=d.pivot(index='market',columns='quarter',values=column).sort_index(axis=1)
    assert wide.notna().all().all()
    values=wide.to_numpy()
    samples=values[:,bootstrap_indices(values.shape[1])].mean(axis=(0,2))
    mean=float(values.mean())
    lo,hi=np.quantile(samples,[.025,.975])
    family_alpha=.05/6
    flo,fhi=np.quantile(samples,[family_alpha/2,1-family_alpha/2])
    loo=[float(np.delete(values,i,axis=1).mean()) for i in range(values.shape[1])]
    return {'mean_pp':mean,'ci95_low_pp':float(lo),'ci95_high_pp':float(hi),
            'ci_family_low_pp':float(flo),'ci_family_high_pp':float(fhi),
            'markets_positive':int((values.mean(axis=1)>1e-12).sum()),
            'market_quarters':values.size,'calendar_quarters':values.shape[1],
            'quarter_win_share':float((values>0).mean()),'loo_min_pp':min(loo),'loo_max_pp':max(loo)}


def comparison_rows(quarters,line):
    rows=[]
    main=c.C[f'line{line}']['primary']
    for fw,data in quarters.groupby('framework'):
        available=set(data.variant)
        if main not in available:continue
        pairs={(v,'native') for v in available if v!='native'}
        pairs|={(main,v) for v in available if v not in {main,'native'}}
        if line==2:pairs.add(('quota_same_day','quota_lag5'))
        for alternative,reference in sorted(pairs):
            pair=data[data.variant==alternative].merge(data[data.variant==reference],on=['market','quarter'],suffixes=('_a','_b'),validate='one_to_one')
            for endpoint in ['net','gross','cost','utility']:
                pair[endpoint]=pair[endpoint+'_pp_a']-pair[endpoint+'_pp_b']
            for period in ['all','2022H2_2023','2024_2026Q1']:
                sub=pair if period=='all' else pair[pair.quarter<'2024Q1'] if period=='2022H2_2023' else pair[pair.quarter>='2024Q1']
                if sub.empty:continue
                for endpoint in ['net','utility']:
                    is_primary=(fw in ['B','M6_q'] and alternative==main and reference==('fixed_exposure' if line==3 else 'native')
                                and endpoint==('utility' if line==3 else 'net') and period=='all')
                    rows.append({'line':line,'framework':fw,'alternative':alternative,'reference':reference,
                                 'endpoint':endpoint,'period':period,'primary':is_primary,
                                 **paired_stats(sub,endpoint),'mean_gross_delta_pp':float(sub.gross.mean()),
                                 'mean_cost_delta_pp':float(sub.cost.mean())})
    return pd.DataFrame(rows)


def repair_attribution(quarters,line):
    if line==1:return pd.DataFrame()
    main=c.C[f'line{line}']['primary']
    selected=quarters[quarters.variant.isin(['native',main])]
    wide=selected.pivot(index=['market','quarter'],columns=['framework','variant'],values='net_pp')
    rows=[]
    for fw in ['B','M6_q']:
        diff=(wide[fw,main]-wide['A',main])-(wide[fw,'native']-wide['A','native'])
        d=diff.rename('delta').reset_index()
        rows.append({'framework':fw,'primary_variant':main,**paired_stats(d,'delta')})
    return pd.DataFrame(rows)


def plots(daily,mean,comparisons,line,results):
    os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix=f'line{line}-mpl-'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    primary=c.C[f'line{line}']['primary']
    selected=['native',primary,'uniform_gate' if line==1 else 'quota_same_day' if line==2 else 'fixed_exposure',
              'static_strength' if line==1 else 'quota_lag5' if line==2 else 'risk_lag5']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,fw in zip(axes,['B','M6_q']):
        d=mean[mean.framework==fw].set_index('variant').reindex(selected)
        ax.bar(np.arange(len(d)),d.cagr_pct,color=['#888888','#d26924','#247fa8','#73a894'])
        ax.set_xticks(np.arange(len(d)),selected,rotation=25,ha='right')
        ax.set_title(fw)
        ax.set_ylabel('Mean market CAGR (%)')
    fig.suptitle(f'Line {line}: actual continuous accounts, cap10, July 2022-March 2026')
    fig.tight_layout();fig.savefig(results/'continuous_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,fw in zip(axes,['B','M6_q']):
        for variant in selected:
            parts=[]
            for market,sub in daily[(daily.framework==fw)&(daily.variant==variant)].groupby('market'):
                nav=pd.Series(np.cumprod(1+sub.sort_values('date').net_return.to_numpy()),index=sub.sort_values('date').date)
                parts.append(nav.rename(market))
            # Calendar alignment is only a descriptive equal-market NAV figure;
            # statistical analysis uses matched complete market quarters.
            matrix=pd.concat(parts,axis=1).sort_index().ffill().fillna(1.)
            ax.plot(matrix.index,matrix.mean(axis=1),label=variant,lw=1.2)
        ax.set_title(fw);ax.set_ylabel('Mean market normalized wealth');ax.legend(fontsize=8)
    fig.suptitle('Each market starts at 1; actual holdings carried into evaluation start')
    fig.tight_layout();fig.savefig(results/'wealth_paths.png',dpi=160);plt.close(fig)


def main(line):
    out,here=c.folders(line)
    results=here/'results'
    results.mkdir(parents=True,exist_ok=True)
    manifests=[];frames=[]
    for market in c.MARKETS:
        p=out/market
        manifest=json.loads((p/'manifest.json').read_text())
        assert manifest['status']=='complete'
        for name,digest in manifest['outputs'].items():assert c.sha(p/name)==digest
        assert manifest['sources']['engine']==c.sha(c.HERE/'research_engine.py')
        assert manifest['sources']['runner']==c.sha(c.HERE/'run_research.py')
        assert manifest['sources']['protocol']==c.sha(c.HERE/'protocol.json')
        manifests.append(manifest)
        frames.append(pd.read_parquet(p/'daily.parquet'))
    daily=pd.concat(frames,ignore_index=True)
    daily=daily[daily.date.between(c.C['activation_date'],c.C['evaluation_end'])].copy()
    daily['quarter']=daily.date.dt.to_period('Q').astype(str)
    records=[];quarter_records=[]
    for (market,fw,variant),d in daily.groupby(['market','framework','variant']):
        records.append({'market':market,'framework':fw,'variant':variant,**metrics(d.sort_values('date'))})
        for quarter,q in d.groupby('quarter'):
            r=q.net_return.to_numpy()
            quarter_records.append({'market':market,'framework':fw,'variant':variant,'quarter':quarter,
                                    'net_pp':100*(np.prod(1+r)-1),'gross_pp':100*(np.prod(1+r+q.cost)-1),
                                    'cost_pp':100*q.cost.sum(),'utility_pp':100*np.sum(r-c.C['line3']['utility_gamma']*r*r/2)})
    bymarket=pd.DataFrame(records)
    bymarket.to_csv(results/'metrics_by_market.csv',index=False)
    mean=bymarket.groupby(['framework','variant']).mean(numeric_only=True).reset_index()
    mean.to_csv(results/'metrics_mean.csv',index=False)
    quarters=pd.DataFrame(quarter_records)
    assert quarters.groupby(['framework','variant']).size().eq(90).all()
    quarters.to_csv(results/'quarterly.csv',index=False)
    comparisons=comparison_rows(quarters,line)
    comparisons.to_csv(results/'paired_comparisons.csv',index=False)
    primary=comparisons[comparisons.primary].copy()
    primary['family_interval_positive']=primary.ci_family_low_pp>0
    primary.to_csv(results/'primary_results.csv',index=False)
    repair_attribution(quarters,line).to_csv(results/'repair_increment_attribution.csv',index=False)
    if line==1:
        decisions=[];group_rows=[]
        for market in c.MARKETS:
            d=pd.read_csv(c.OUT/'cache'/market/'decisions.csv',parse_dates=['date'])
            decisions.append(d[d.date.between(c.C['activation_date'],c.C['evaluation_end'])])
            g=pd.read_parquet(out/market/'groups.parquet')
            g=g[g.date.between(c.C['activation_date'],c.C['evaluation_end'])]
            for key,part in g.groupby(['market','framework','variant','group']):
                group_rows.append(dict(zip(['market','framework','variant','group'],key))|metrics(part.sort_values('date')))
        decisions=pd.concat(decisions,ignore_index=True)
        decisions.to_csv(results/'gate_decisions.csv',index=False)
        decisions['half']=decisions.strength==.5
        decisions.groupby(['framework','group']).agg(decisions=('strength','size'),half_count=('half','sum'),
                                                   mean_strength=('strength','mean'),mean_base_ic=('base_ic','mean'),mean_delta_ic=('delta_ic','mean')).to_csv(results/'gate_summary.csv')
        pd.DataFrame(group_rows).to_csv(results/'group_metrics.csv',index=False)
    elif line==2:
        budget=daily.groupby(['market','framework','variant'])[['planned_exits','completed_exits','requested_quota','turnover','cost']].sum().reset_index()
        budget['planned_to_requested_ratio']=budget.planned_exits/budget.requested_quota
        budget.to_csv(results/'budget_utilization.csv',index=False)
    else:
        rows=[]
        for market in c.MARKETS:
            cached=json.loads((c.OUT/'cache'/market/'manifest.json').read_text())
            rows.append({'market':market,'fixed_training_exposure':cached['fixed_exposure']})
        pd.DataFrame(rows).to_csv(results/'fixed_exposure_calibration.csv',index=False)
    plots(daily,mean,comparisons,line,results)
    (results/'manifest.json').write_text(json.dumps({'status':'complete','line':line,'evaluation_start':c.C['activation_date'],
                                                    'evaluation_end':c.C['evaluation_end'],'execution_cap':.1,
                                                    'report_sha256':c.sha(__file__),'protocol_sha256':c.sha(c.HERE/'protocol.json'),
                                                    'market_manifests':manifests,'primary_results':primary.to_dict('records'),
                                                    'interpretation':'Actual continuous-account replay; previously examined history.'},indent=2))
    print(f'LINE {line} PRIMARY\n'+primary[['framework','alternative','reference','endpoint','mean_pp','ci95_low_pp','ci95_high_pp','ci_family_low_pp','ci_family_high_pp','markets_positive','loo_min_pp']].to_string(index=False))
    print(mean[mean.variant.isin(['native',c.C[f'line{line}']['primary'],'fixed_exposure' if line==3 else 'uniform_gate' if line==1 else 'quota_same_day'])][['framework','variant','cagr_pct','annual_cost_pct','sharpe','max_drawdown_pct','mean_actual_exposure_pct']].round(4).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--line',type=int,choices=[1,2,3],required=True)
    main(parser.parse_args().line)
