"""Independent data-clock checks and paired summaries of the timing controls."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import timing_replay as t

HERE=Path(__file__).resolve().parent
EXISTING=['lookback63_q','lookback252_q','observed_only_q']

def main():
    audits=[];monthly={};allrows=[]
    for market in t.MARKETS:
        folder=HERE/market
        full=pd.read_parquet(folder/'complete_shadows.parquet')
        z=full[full.inception=='2019'].copy()
        same=pd.DatetimeIndex(z.order_date).to_period('Q')==pd.DatetimeIndex(z.settlement_date).to_period('Q')
        z=z.loc[same].set_index('order_date')
        names=['original','liq20_high','liq20_low','vol20_high','vol20_low']
        q=(1+z[names]).groupby(z.index.to_period('Q')).prod()-1
        old=pd.read_csv(t.ROOT/f'runs/unified_six_markets/{market}/candidate_history.csv')
        old=old.pivot(index='quarter',columns='candidate',values='return').rename(columns={
            'liquidity_high_soft':'liq20_high','liquidity_low_soft':'liq20_low',
            'volatility_high_soft':'vol20_high','volatility_low_soft':'vol20_low'})
        old.index=pd.PeriodIndex(old.index,freq='Q')
        common=q.index.intersection(old.index)
        berr=float(abs(q.loc[common,names]-old.loc[common,names]).to_numpy().max())
        assert berr<2e-11,(market,berr)
        frame=pd.read_parquet(t.r.c.OUT/'cache'/market/'frame.parquet',columns=['date'])
        dates=pd.DatetimeIndex(frame.date.unique())
        original,bchoices,_=t.policies(market,dates,full)
        decision=dates[dates.to_period('Q')==pd.Period('2023Q1')][0]
        j=dates.get_loc(decision);previous=dates[j-1]
        changed=full.copy();mask=changed.order_date>=previous
        for n,c in enumerate(t.CANDS):changed.loc[mask,c]+=.001*(n+1)
        modified,cb,_=t.policies(market,dates,changed)
        errors={name:float(np.max(abs(original[name][:j+1]-modified[name][:j+1]))) for name in original}
        assert max(errors.values())==0,(market,errors)
        for key in bchoices:
            for q0,choice in bchoices[key].items():
                if q0<='2023Q1':assert cb[key][q0]==choice,(market,key,q0)
        audits.append({'market':market,'B2019_omitted_label_quarterly_max_error':berr,
            'decision_checked':str(decision.date()),'perturbed_order_start':str(previous.date()),
            'new_M6_policy_max_change_through_decision':errors,
            'B_choices_unchanged_through_decision':True})
        new=pd.read_parquet(folder/'daily.parquet')
        olddaily=pd.read_parquet(t.ROOT/'runs/m6_explained'/market/'daily.parquet')
        olddaily=olddaily[olddaily.method.isin(EXISTING)]
        d=pd.concat([new,olddaily],ignore_index=True)
        d=d[d.date.between('2022-07-01','2026-04-30')]
        w=d.pivot(index='date',columns='method',values='net_return').sort_index()
        m=(1+w).groupby(w.index.to_period('M')).prod()-1
        assert len(m)==46
        monthly[market]=m
        allrows.append(m.rename_axis('month').reset_index().assign(market=market))
    pd.concat(allrows,ignore_index=True).to_csv(HERE/'all_timing_monthly.csv',index=False)
    (HERE/'clock_validation.json').write_text(json.dumps(audits,indent=2)+'\n')
    contrasts=[(m,t.ANCHORS[m]) for m in t.METHODS[3:]]+[(m,'M6_q') for m in EXISTING]+[('M6_full_2019','M6_full_2018')]
    cube=np.stack([np.column_stack([100*(monthly[m][a]-monthly[m][b]) for a,b in contrasts]) for m in t.MARKETS],axis=1)
    # axis:46months x6markets x11contrasts; all draws share the same month indices.
    assert cube.shape==(46,6,11)
    rows=[]
    for block in [3,6]:
        rng=np.random.default_rng(20261122+block);draw=[]
        for start in range(0,50000,500):
            b=min(500,50000-start)
            starts=rng.integers(0,46,size=(b,int(np.ceil(46/block))))
            ix=((starts[:,:,None]+np.arange(block))%46).reshape(b,-1)[:,:46]
            draw.append(cube[ix].mean(axis=1))
        draw=np.concatenate(draw)
        obs=cube.mean(axis=0);lo,hi=np.quantile(draw,[.025,.975],axis=0)
        for i,market in enumerate(t.MARKETS):
            for j,(a,b) in enumerate(contrasts):
                rows.append({'market':market,'method':a,'reference':b,'block_months':block,
                    'mean_pp':obs[i,j],'ci95_low_pp':lo[i,j],'ci95_high_pp':hi[i,j],
                    'win_pct':100*(cube[:,i,j]>1e-10).mean(),'months':46})
        aggregate=cube.mean(axis=1);aggregate_draw=draw.mean(axis=1)
        lo,hi=np.quantile(aggregate_draw,[.025,.975],axis=0)
        for j,(a,b) in enumerate(contrasts):
            rows.append({'market':'equal_universe','method':a,'reference':b,'block_months':block,
                'mean_pp':aggregate[:,j].mean(),'ci95_low_pp':lo[j],'ci95_high_pp':hi[j],
                'win_pct':100*(aggregate[:,j]>1e-10).mean(),'months':46})
    pd.DataFrame(rows).to_csv(HERE/'timing_account_inference.csv',index=False)
    (HERE/'account_inference_design.json').write_text(json.dumps({'draws':50000,'blocks_months':[3,6],
        'seed':'20261122 + block length','contrasts':contrasts,
        'intervals':'Pointwise95percentile intervals only; exploratory timing and data-clock diagnostics, not a new confirmatory family.',
        'synchronization':'Each monthly bootstrap index is applied to every market, policy and contrast; equal-universe means formed before inference.',
        'activation':'New policy accounts clone their appropriate native B or M6 cash and holdings before first July2022 trade; existing63/252/observed-only clone nativeM6 the same way.'},indent=2)+'\n')
    inputs=[t.ROOT/p for p in [
        'configs/unified_benchmark.json','configs/factor_repair_us.json',
        'runs/unified_six_markets/factor_directions.json','runs/v5_long/m6_q/weights.csv',
        'scripts/run_unified_study.py','src/factor_repair/data.py',
        'src/factor_repair/evaluation.py','src/factor_repair/execution.py',
        'possible_dir/m6_explained/research.py',
        'possible_dir/v23_rank_quality/research_engine.py',
        'possible_dir/v23_rank_quality/study_common.py',
        'possible_dir/v18_decision_lifetime/diagnose.py']]
    for market in t.MARKETS:
        inputs+=sorted((t.ROOT/t.PLAN['data_root']/'panels'/market).glob('panel-*.parquet'))
        inputs += [t.ROOT/f'runs/{v}/{kind}/{market}.parquet' for v in ['b_ml_v2','v5_long'] for kind in ['raw','shadow']]
        inputs += [t.r.c.OUT/'cache'/market/n for n in ['frame.parquet','ranks.npy','tilts.npy','manifest.json']]
        inputs += [t.ROOT/f'runs/unified_six_markets/{market}/{n}' for n in ['candidate_history.csv','base_operations.csv']]
        inputs += [t.ROOT/f'runs/v20_repair_necessity/{market}/baseline_daily.parquet',t.ROOT/f'runs/m6_explained/{market}/daily.parquet']
    manifest={'repository_inputs':{str(p.relative_to(t.ROOT)):t.sha(p) for p in inputs},
              'analysis_code':{p.name:t.sha(p) for p in [HERE/'timing_replay.py',HERE/'common_date_persistence.py',Path(__file__)]},
              'purpose':'Pins historical inputs read by the reviewer-requested timing and clock analyses; does not certify a prospective data freeze.'}
    (HERE/'timing_source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pd.DataFrame(rows).query("market=='equal_universe' and block_months==3")[['method','reference','mean_pp','ci95_low_pp','ci95_high_pp']].to_string(index=False))

if __name__=='__main__':main()
