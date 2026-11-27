"""Reproduce native monthly results and add declared, synchronized retrospective diagnostics.

Only reads archived accounts. No strategy replay, new trading decisions, or model fitting
beyond explicitly labelled descriptive benchmark regressions. Run with QuantAleph/.venv/bin/python.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1]
MARKETS = ['sp500', 'nasdaq100', 'csi300', 'star50', 'sse50', 'csi1000']
METHODS = ['A', 'B', 'M6_q']
CONTRASTS = [('M6_minus_A','M6_q','A'), ('B_minus_A','B','A'), ('M6_minus_B','M6_q','B')]
BEGIN, END = '2022-07-01', '2026-04-30'
DRAWS, TOL = 50000, 1e-10

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def paired(x):
    return pd.DataFrame({name: 100*(x[a]-x[b]) for name,a,b in CONTRASTS}, index=x.index)

def monthly(x):
    return (1+x).groupby(x.index.to_period('M')).prod()-1

def means_and_wins(x, universe, **labels):
    return [dict(market=universe, contrast=c, n_months=len(x), mean_pp=float(x[c].mean()),
                 win_pct=float((x[c]>100*TOL).mean()*100), **labels) for c in x]

def bootstrap(common):
    keys = [(market,c) for market in MARKETS for c,_,_ in CONTRASTS]
    delta = np.column_stack([paired(common[m])[c].to_numpy() for m,c in keys])
    average = np.stack([paired(common[m]).to_numpy() for m in MARKETS]).mean(axis=0)
    assert delta.shape==(46,18)
    rows=[]
    for block in [3,6]:
        seed=20261122+block
        rng=np.random.default_rng(seed)
        starts=rng.integers(46,size=(DRAWS,int(np.ceil(46/block))))
        indices=((starts[:,:,None]+np.arange(block))%46).reshape(DRAWS,-1)[:,:46]
        counts=np.zeros((DRAWS,46))
        np.add.at(counts,(np.arange(DRAWS)[:,None],indices),1/46)
        # Every market, contrast and equal-universe mean uses these same date draws.
        for matrix,labels,family in [(delta,keys,18), (average,[('equal_universe',c) for c,_,_ in CONTRASTS],3)]:
            draws=counts@matrix
            lo,hi,flo,fhi=np.quantile(draws,[.025,.975,.025/family,1-.025/family],axis=0)
            for j,(market,c) in enumerate(labels):
                rows.append(dict(market=market,contrast=c,block_months=block,n_months=46,
                    mean_pp=matrix[:,j].mean(),win_pct=(matrix[:,j]>100*TOL).mean()*100,
                    point_low=lo[j],point_high=hi[j],family_low=flo[j],family_high=fhi[j],
                    family_size=family,draws=DRAWS,seed=seed))
    return pd.DataFrame(rows)

def hac_regression(y,x,lag):
    """OLS with a Bartlett/Newey-West covariance, fixed lag and n/(n-k) correction."""
    y=np.asarray(y,float);x=np.asarray(x,float)
    X=np.column_stack([np.ones(len(y)),x]);n,k=X.shape
    inv=np.linalg.inv(X.T@X);coef=inv@X.T@y
    resid=y-X@coef;scores=X*resid[:,None]
    meat=scores.T@scores
    for ell in range(1,lag+1):
        cross=scores[ell:].T@scores[:-ell]
        meat+=(1-ell/(lag+1))*(cross+cross.T)
    cov=(n/(n-k))*inv@meat@inv
    se=np.sqrt(np.diag(cov))
    return dict(intercept_pp=float(coef[0]),beta=float(coef[1]),intercept_hac_se_pp=float(se[0]),
                intercept_low=float(coef[0]-1.96*se[0]),intercept_high=float(coef[0]+1.96*se[0]),
                r_squared=float(1-np.sum(resid**2)/np.sum((y-y.mean())**2)),n_months=n,hac_lag=lag)

def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    source_files=[root/'configs/unified_benchmark.json',root/'src/factor_repair/research_data.py',
                  root/'src/factor_repair/execution.py'];raws={};common={};bench={};risk=[];quality=[];exposures=[];errors=[]
    legacy=pd.read_csv(root/'possible_dir/m6_explained/results/mechanism/monthly_returns.csv')
    source_files.append(root/'possible_dir/m6_explained/results/mechanism/monthly_returns.csv')
    legacy_perf=pd.read_csv(root/'possible_dir/m6_explained/results/mechanism/performance.csv')
    source_files.append(root/'possible_dir/m6_explained/results/mechanism/performance.csv')
    for market in MARKETS:
        folder=root/'runs/m6_explained/mechanism'/market
        paths=[folder/'daily.parquet',folder/'factor_daily.parquet',folder/'manifest.json']
        source_files+=paths
        raw=pd.read_parquet(paths[0],filters=[('method','in',METHODS)])
        raw=raw[raw.date.between(BEGIN,END)].copy()
        f=pd.read_parquet(paths[1],filters=[('method','in',METHODS)])
        f=f[f.date.between(BEGIN,END)].copy()
        names=[c for c in f if c not in ['date','method']]
        assert len(names)==41
        ref=raw.set_index(['date','method']).net_return.sort_index()
        observed=f.set_index(['date','method'])[names].mean(axis=1).sort_index()
        err=float(abs(observed-ref).max());assert err<1e-14
        d=raw.pivot(index='date',columns='method',values='net_return')[METHODS]
        x=monthly(d);assert len(x)==46 and x.index[0]==pd.Period('2022-07') and x.index[-1]==pd.Period('2026-04')
        prior=legacy[(legacy.market==market)&legacy.month.between('2022-07','2026-04')].set_index('month')[METHODS]
        prior.index=pd.PeriodIndex(prior.index,freq='M')
        montherr=float(abs(x-prior).max().max());assert montherr<1e-13
        b=raw.pivot(index='date',columns='method',values='benchmark_return')[METHODS]
        assert np.max(abs(b.to_numpy()-b.A.to_numpy()[:,None]))<1e-15
        mb=monthly(b[['A']]).A
        raws[market]=raw;common[market]=x;bench[market]=mb
        errors.append(dict(market=market,factor_aggregation_max_error=err,monthly_max_error=montherr))
        for method in METHODS:
            r=d[method];fields=raw[raw.method==method]
            nav=np.r_[1,np.cumprod(1+r)]
            row=dict(market=market,method=method,n_sessions=len(r),n_order_months=len(x),
                cumulative_net_pct=100*(nav[-1]-1),annual_vol_pct=100*r.std(ddof=1)*np.sqrt(252),
                max_drawdown_depth_pct=-100*(nav/np.maximum.accumulate(nav)-1).min(),
                mean_daily_two_sided_turnover_pct=100*fields.turnover.mean(),
                mean_daily_fee_bp=10000*fields.cost.mean(),
                sum_daily_fee_nav_pct=100*fields.cost.sum())
            p=legacy_perf.query('period == "common46" and market == @market and method == @method').iloc[0]
            for a,bb,scale in [('cumulative_net_pct','total_return',100),('annual_vol_pct','annual_vol',100),
                              ('max_drawdown_depth_pct','max_drawdown',-100),('mean_daily_two_sided_turnover_pct','mean_daily_turnover',100),
                              ('mean_daily_fee_bp','mean_daily_cost_bp',1)]:
                assert abs(row[a]-p[bb]*scale)<1e-10,(a,row[a],p[bb])
            risk.append(row)
            quality.append(dict(market=market,method=method,mean_stale_weight_pct=100*fields.stale_weight.mean(),
                                max_stale_weight_pct=100*fields.stale_weight.max(),
                                mean_blocked_buy_nav_pct=100*fields.blocked_buy.mean(),
                                mean_blocked_sell_nav_pct=100*fields.blocked_sell.mean(),
                                mean_cash_weight_pct=100*fields.cash_weight.mean()))
            for lag in [3,6]:
                reg=hac_regression(x[method]*100,mb*100,lag)
                exposures.append(dict(market=market,method=method,**reg))
    all_month=pd.concat([x.assign(market=m).rename_axis('order_month').reset_index() for m,x in common.items()],ignore_index=True)
    all_month.to_csv(out/'native_monthly_returns.csv',index=False)
    inf=bootstrap(common);inf.to_csv(out/'primary_inference.csv',index=False)
    pd.DataFrame(risk).to_csv(out/'risk_cost_table.csv',index=False)
    pd.DataFrame(quality).to_csv(out/'data_quality_summary.csv',index=False)
    pd.DataFrame(exposures).to_csv(out/'benchmark_exposure.csv',index=False)
    deltas={m:paired(x) for m,x in common.items()}
    avg=sum(deltas.values())/len(deltas)
    panels={**deltas,'equal_universe':avg}
    endpoints=[];dropyear=[];dropmarket=[];regress=[]
    for market,x in panels.items():
        for window,part in [('Jul2022_Mar2026',x.loc[:'2026-03']),('Jul2022_Apr2026',x),('Apr2026_only',x.loc['2026-04':])]:
            endpoints+=means_and_wins(part,market,window=window)
        for year in [2022,2023,2024,2025,2026]:
            part=x[x.index.year!=year]
            dropyear+=means_and_wins(part,market,omitted_year=year)
    for market in MARKETS:
        x=sum(v for k,v in deltas.items() if k!=market)/(len(MARKETS)-1)
        dropmarket+=means_and_wins(x,'equal_universe',omitted_market=market,n_included_markets=5)
        for contrast in deltas[market]:
            for lag in [3,6]:
                # Regress paired monthly difference on same universe's raw index return.
                # This is an index exposure adjustment, not a full risk-factor alpha.
                reg=hac_regression(deltas[market][contrast],bench[market]*100,lag)
                regress.append(dict(market=market,contrast=contrast,raw_mean_pp=deltas[market][contrast].mean(),**reg))
    pd.DataFrame(endpoints).to_csv(out/'endpoint_sensitivity.csv',index=False)
    pd.DataFrame(dropyear).to_csv(out/'leave_year_out.csv',index=False)
    pd.DataFrame(dropmarket).to_csv(out/'leave_universe_out.csv',index=False)
    pd.DataFrame(regress).to_csv(out/'paired_benchmark_adjustment.csv',index=False)
    # OLS is linear in its dependent variable. Independently check that each paired
    # intercept/beta equals the difference of the two strategy regressions.
    exposure_frame=pd.DataFrame(exposures).set_index(['market','method','hac_lag'])
    for reg in regress:
        _,left,right=next(t for t in CONTRASTS if t[0]==reg['contrast'])
        a=exposure_frame.loc[(reg['market'],left,reg['hac_lag'])]
        b=exposure_frame.loc[(reg['market'],right,reg['hac_lag'])]
        assert abs(reg['intercept_pp']-(a.intercept_pp-b.intercept_pp))<1e-12
        assert abs(reg['beta']-(a.beta-b.beta))<1e-12
    # Conditional accounting stress: original daily returns minus incremental cost per
    # dollar of observed two-sided traded NAV. Does not rerun trades or cash constraints.
    stress=[];stress_effect=[]
    for extra_bp in [0,5,10,20]:
        stressed={}
        for market,raw in raws.items():
            rt=raw.copy();rt['stressed_return']=rt.net_return-(extra_bp/10000)*rt.turnover
            d=rt.pivot(index='date',columns='method',values='stressed_return')[METHODS]
            assert (d>-1).all().all()
            mm=monthly(d);stressed[market]=paired(mm)
            for method in METHODS:
                nav=np.r_[1,np.cumprod(1+d[method])]
                stress.append(dict(market=market,method=method,extra_cost_bp_per_traded_nav=extra_bp,
                    cumulative_net_pct=100*(nav[-1]-1),mean_monthly_net_pct=100*mm[method].mean(),
                    mean_extra_daily_cost_bp=extra_bp*raw[raw.method==method].turnover.mean()))
            stress_effect+=means_and_wins(paired(mm),market,extra_cost_bp_per_traded_nav=extra_bp)
        avg_stressed=sum(stressed.values())/6
        stress_effect+=means_and_wins(avg_stressed,'equal_universe',extra_cost_bp_per_traded_nav=extra_bp)
        for method in METHODS:
            frame=pd.DataFrame([r for r in stress if r['method']==method and r['extra_cost_bp_per_traded_nav']==extra_bp and r['market'] in MARKETS])
            stress.append(dict(market='equal_universe',method=method,extra_cost_bp_per_traded_nav=extra_bp,
                cumulative_net_pct=frame.cumulative_net_pct.mean(),mean_monthly_net_pct=frame.mean_monthly_net_pct.mean(),
                mean_extra_daily_cost_bp=frame.mean_extra_daily_cost_bp.mean()))
    pd.DataFrame(stress).to_csv(out/'slippage_strategy_summary.csv',index=False)
    pd.DataFrame(stress_effect).to_csv(out/'slippage_paired_effects.csv',index=False)
    # Secondary conservative reference retaining the previous mechanism family's sizes.
    # Same seed/draws means only family size changes, useful to avoid treating the new
    # smaller family as evidence that the previously reused history became confirmatory.
    legacy_family=[]
    for block in [3,6]:
        rng=np.random.default_rng(20261122+block)
        starts=rng.integers(46,size=(DRAWS,int(np.ceil(46/block))))
        ix=((starts[:,:,None]+np.arange(block))%46).reshape(DRAWS,-1)[:,:46]
        for market,x in panels.items():
            family=8 if market=='equal_universe' else 48
            draws=x.to_numpy()[ix].mean(axis=1)
            lo,hi=np.quantile(draws,[.025/family,1-.025/family],axis=0)
            for j,contrast in enumerate(x):
                legacy_family.append(dict(market=market,contrast=contrast,block_months=block,family_size=family,
                                          family_low=lo[j],family_high=hi[j],mean_pp=x[contrast].mean()))
    pd.DataFrame(legacy_family).to_csv(out/'conservative_family_sensitivity.csv',index=False)
    manifest=dict(script_sha256=digest(Path(__file__)),sources=[dict(path=str(p.relative_to(root)),sha256=digest(p)) for p in source_files],
        validation=errors,protocol=dict(primary_contrast='M6_minus_A',secondary_contrasts=['B_minus_A','M6_minus_B'],
            months=46,order_start=BEGIN,order_end=END,bootstrap='synchronous circular blocks, percentile intervals',
            blocks=[3,6],draws=DRAWS,seed_rule='20261122 + block_months',individual_family=18,aggregate_family=3,
            inferential_status='retrospective revised endpoint specification; not a preregistered or untouched holdout',
            cost_stress='r_stressed = r_native - (extra_bp/10000)*turnover_native; paths and cash constraints not replayed',
            benchmark_adjustment='monthly difference on intercept + raw same-universe index return; Bartlett HAC lags3/6, n/(n-2) correction; normal95 interval; no multiplicity correction'))
    (out/'statistics_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(inf.query('market == "equal_universe"').to_string(index=False))
    print('\nSTAR endpoint:\n',pd.DataFrame(endpoints).query('market == "star50"').to_string(index=False))
    print('\nRisk:\n',pd.DataFrame(risk).round(4).to_string(index=False))
    print('\nStress equal:\n',pd.DataFrame(stress).query('market == "equal_universe"').round(5).to_string(index=False))
    print('\nAll outputs saved to',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    main(args.root,args.out)
