"""Extract archived mechanism evidence and analyze the revision's fixed-strength controls."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('QUANTALEPH_ROOT', Path(__file__).resolve().parents[2]))
SOURCE=ROOT/'possible_dir/m6_explained/results/mechanism'
MARKETS=['sp500','nasdaq100','csi300','star50','sse50','csi1000']
MONTHS=pd.period_range('2022-07','2026-04',freq='M').astype(str)
SEED=2026112203
DRAWS=50000

def monthly(d):
    z=d.copy();z['month']=pd.to_datetime(z.date).dt.to_period('M').astype(str)
    q=z.groupby(['month','method']).net_return.apply(lambda x:np.prod(1+x)-1).unstack('method')
    return q.loc[MONTHS]

def inference(arr,contrasts,label):
    # Input array: 46 synchronized months x six markets x contrasts.
    assert arr.shape==(46,6,len(contrasts)) and np.isfinite(arr).all()
    rows=[]
    for block in [3,6]:
        rng=np.random.default_rng(SEED+block)
        draws=[]
        for start in range(0,DRAWS,1000):
            count=min(1000,DRAWS-start)
            first=rng.integers(0,46,size=(count,int(np.ceil(46/block))))
            ix=((first[:,:,None]+np.arange(block))%46).reshape(count,-1)[:,:46]
            draws.append(arr[ix].mean(axis=1))
        samples=np.concatenate(draws)
        for j,market in enumerate(MARKETS+['equal_universe']):
            x=arr[:,j] if j<6 else arr.mean(axis=1)
            boot=samples[:,j] if j<6 else samples.mean(axis=1)
            family=6*len(contrasts) if j<6 else len(contrasts)
            for k,contrast in enumerate(contrasts):
                lo,hi=np.quantile(boot[:,k],[.025,.975])
                slo,shi=np.quantile(boot[:,k],[.05/(2*family),1-.05/(2*family)])
                rows.append(dict(family_label=label,market=market,contrast=contrast,block_months=block,
                                 mean_pp=x[:,k].mean(),point_low_pp=lo,point_high_pp=hi,
                                 adjusted_low_pp=slo,adjusted_high_pp=shi,family_size=family,
                                 win_pct=100*(x[:,k]>0).mean(),months=46,draws=DRAWS,seed=SEED+block))
    return pd.DataFrame(rows)

def main():
    native=pd.read_csv(SOURCE/'monthly_returns.csv')
    native=native[native.month.isin(MONTHS)]
    assert len(native)==276
    w=pd.read_csv(SOURCE/'window_attribution.csv')
    w=w[(w.period=='common46')&(w.component=='extra_windows')].pivot(index='market',columns='normalization',values='mean_pp')
    fix=pd.read_csv(SOURCE/'followup_m2_strength.csv').query("period=='common46'").set_index('market')
    archive=pd.read_csv(SOURCE/'inference.csv')
    table=fix.loc[MARKETS,['M2_q_minus_B_pp','M2_full_minus_B_pp','M6_q_minus_B_pp','M6_minus_M2_full_pp']].copy()
    table['extra_windows_native_pp']=w.loc[MARKETS,'native']
    table['extra_windows_matched_G_pp']=w.loc[MARKETS,'matched_G']
    table.loc['equal_universe']=table.mean()
    table.reset_index().to_csv(HERE/'existing_strength_controls.csv',index=False)
    archive.to_csv(HERE/'archived_mechanism_inference.csv',index=False)
    branches=pd.read_csv(SOURCE/'quarter_branches.csv')
    branches=branches[(branches.quarter>='2022Q3')&(branches.quarter<='2026Q1')]
    assert len(branches)==6*15*4
    branchrows=[]
    for method,g in branches.groupby('method'):
        for market in MARKETS+['equal_universe']:
            z=g[g.market==market] if market!='equal_universe' else g
            branchrows.append({'market':market,'method':method,'quarter_start':'2022Q3','quarter_end':'2026Q1',
                               'market_quarters':len(z),'mean_same_B_state_pp':z.branch_minus_B_pp.mean(),
                               'mean_continuous_pp':z.continuous_minus_B_pp.mean(),
                               'branch_win_pct':100*(z.branch_minus_B_pp>0).mean(),
                               'continuous_win_pct':100*(z.continuous_minus_B_pp>0).mean()})
    pd.DataFrame(branchrows).to_csv(HERE/'same_B_state_quarter_summary.csv',index=False)
    branches.to_csv(HERE/'same_B_state_quarter_detail.csv',index=False)
    contrasts=['M6_minus_M2_native','M6_minus_M2_matched_G','M6_minus_M2_fixed_L1',
               'M6_dynamic_L1_minus_M2_dynamic_L1',
               'M6_dynamic_minus_static_L1','M2_dynamic_minus_static_L1']
    arrays=[];newmonthly=[];summaries=[]
    for market in MARKETS:
        base=native[native.market==market].set_index('month').loc[MONTHS]
        fixedpath=ROOT/'runs/m6_explained/mechanism/m2_strength'/market/'daily.parquet'
        fixed=monthly(pd.read_parquet(fixedpath))
        d=pd.read_parquet(HERE/market/'daily.parquet')
        new=monthly(d)
        np.testing.assert_allclose(new.M6_native,base.M6_q,atol=1e-14,rtol=0)
        np.testing.assert_allclose(fixed.M6_q,base.M6_q,atol=1e-14,rtol=0)
        newmonthly.append(new.reset_index().assign(market=market))
        vals=np.column_stack([base.M6_q-base.M2_q,base.M6_q-base.M2_q_G,
                              base.M6_q-fixed.M2_full,
                              new.M6_dynamic_L1-new.M2_dynamic_L1,
                              new.M6_dynamic_L1-new.M6_static_L1,
                              new.M2_dynamic_L1-new.M2_static_L1])*100
        arrays.append(vals)
        for name in new.columns:
            row={'market':market,'method':name,'cumulative_net_pct':100*(np.prod(1+new[name])-1)}
            for reference in ['M6_native','M6_static_L1','M2_static_L1']:
                gap=new[name]-new[reference]
                row['mean_monthly_vs_'+reference+'_pp']=100*gap.mean()
                row['win_pct_vs_'+reference]=100*(gap>0).mean()
            summaries.append(row)
    panel=np.stack(arrays,axis=1)
    estimates=inference(panel,contrasts,'revision_mechanisms_six')
    estimates.to_csv(HERE/'mechanism_revision_inference.csv',index=False)
    # Save explicit pairs for the main statistical pipeline / independent verification.
    long=[]
    for j,market in enumerate(MARKETS):
        for i,month in enumerate(MONTHS):
            long.append({'market':market,'month':month,**dict(zip(contrasts,panel[i,j]))})
    pd.DataFrame(long).to_csv(HERE/'mechanism_monthly_contrasts_pp.csv',index=False)
    pd.concat(newmonthly,ignore_index=True).to_csv(HERE/'static_strength_monthly_returns.csv',index=False)
    pd.DataFrame(summaries).to_csv(HERE/'static_strength_performance.csv',index=False)
    # Use the six-contrast family throughout; do not select a smaller family after observing results.
    (HERE/'static_strength_inference.csv').unlink(missing_ok=True)
    manifest={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'source_paths':[str(SOURCE/k) for k in ['monthly_returns.csv','window_attribution.csv','followup_m2_strength.csv','inference.csv','quarter_branches.csv']],
              'contrast_definitions':contrasts,'monthly_units':'percentage points',
              'inference':'50k paired circular 3/6-month draws; same month indices across all markets and contrasts; percentile CIs; Bonferroni over 36 market contrasts or separate6 equal-universe contrasts.',
              'initialization':'First3 contrasts native-inception; final3 contrasts clone M6 once beforeJuly2022; all share same46order-months.',
              'status':'explanatory retrospective followup, no research-search-adjusted significance'}
    extra_sources=[HERE/m/'daily.parquet' for m in MARKETS]
    extra_sources += [ROOT/'runs/m6_explained/mechanism/m2_strength'/m/'daily.parquet' for m in MARKETS]
    all_sources=[Path(p) for p in manifest['source_paths']]+extra_sources
    manifest['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in all_sources}
    (HERE/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(table.round(5).to_string())
    print(estimates[(estimates.market=='equal_universe')&(estimates.block_months==3)].round(5).to_string(index=False))
    print(pd.DataFrame(branchrows).query("market=='equal_universe'").round(5).to_string(index=False))

if __name__=='__main__':main()
