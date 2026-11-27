#!/usr/bin/env python3
"""Time-boundary, source, shared-state and execution-budget audits."""
import argparse
import json
import numpy as np
import pandas as pd
import study_common as c
import prepare


def audit_inputs():
    total=0
    for market in c.MARKETS:
        folder=c.OUT/'cache'/market
        meta=json.loads((folder/'manifest.json').read_text())
        assert meta['sources']=={**c.source_fingerprint(market),'prepare':c.sha(c.HERE/'prepare.py')}
        for name,digest in meta['outputs'].items():assert c.sha(folder/name)==digest
        frame=pd.read_parquet(folder/'frame.parquet')
        dates=pd.DatetimeIndex(frame.date.unique())
        ends=frame.groupby('date').label_end.max().reindex(dates)
        ic=pd.read_parquet(folder/'ic.parquet')
        indexed={(q,fw,g):d.set_index('date').sort_index() for (q,fw,g),d in ic.groupby(['quarter','framework','group'])}
        d=pd.read_csv(folder/'decisions.csv',parse_dates=['date','window_start','known_through','known_label_end','policy_known_date'])
        for row in d.itertuples():
            pos=dates.get_loc(row.date)
            stop=max(0,pos-1)
            start=max(0,stop-c.C['line1']['history_sessions'])
            assert row.observations==stop-start
            assert row.policy_known_date<=row.date
            assert str(row.policy_known_date.date())==meta['policy_metadata'][row.quarter]['policy_known_date']
            if stop:
                assert row.known_through==dates[stop-1]
                assert row.known_label_end==ends.iloc[stop-1] and row.known_label_end<row.date
            history=indexed[row.quarter,row.framework,row.group].reindex(dates[start:stop])
            expected=prepare.gate(history.base_ic,history.delta_ic)
            assert row.eligible==expected['eligible'] and row.strength==expected['strength']
            if row.eligible:
                np.testing.assert_allclose([row.base_ic,row.delta_ic,row.delta_q80],
                                           [expected['base_ic'],expected['delta_ic'],expected['delta_q80']],atol=1e-14,rtol=0)
        uniform=pd.read_csv(folder/'uniform.csv',parse_dates=['date'])
        training=uniform[uniform.date.between(c.C['calibration_start'],c.C['calibration_end'])]
        for fw,value in training.groupby('framework').uniform_strength.mean().items():
            np.testing.assert_allclose(value,meta['fixed_strength'][fw],atol=1e-14)
        risk=pd.read_csv(folder/'risk.csv',parse_dates=['date','known_label_end','budget_decision_date'])
        known=risk.known_label_end.notna()
        assert (risk.loc[known,'known_label_end']<risk.loc[known,'budget_decision_date']).all()
        recomputed,fixed=prepare.risk_budget(c.native_daily(market),dates,ends)
        np.testing.assert_allclose(risk[['rho','rho_lag5']],recomputed[['rho','rho_lag5']],atol=1e-14,rtol=0)
        np.testing.assert_allclose(fixed,meta['fixed_exposure'],atol=1e-14)
        total+=len(d)
        print(f'{market}: source/cache hashes, IC decisions, risk timing PASS',flush=True)
    output=c.HERE/'results'
    output.mkdir(parents=True,exist_ok=True)
    (output/'input_audit.json').write_text(json.dumps({'status':'passed','monthly_group_decisions_recomputed':total,
                                                    'risk_sources_checked':len(c.MARKETS),'audit_code_sha256':c.sha(__file__)},indent=2))


def audit_line(line):
    out,here=c.folders(line)
    results=here/'results';results.mkdir(parents=True,exist_ok=True)
    rows=0;maximum=0.;budget_error=0.
    for market in c.MARKETS:
        folder=out/market
        manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['status']=='complete'
        assert manifest['sources']=={'cache_manifest':c.sha(c.OUT/'cache'/market/'manifest.json'),
                                     'runner':c.sha(c.HERE/'run_research.py'),'engine':c.sha(c.HERE/'research_engine.py'),
                                     'protocol':c.sha(c.HERE/'protocol.json'),'line':line}
        for name,digest in manifest['outputs'].items():assert c.sha(folder/name)==digest
        validation=pd.read_csv(folder/'validation.csv')
        assert validation.error.max()<2e-11
        maximum=max(maximum,float(validation.error.max()))
        d=pd.read_parquet(folder/'daily.parquet')
        assert not d.duplicated(['date','framework','variant']).any()
        assert (d.net_return>-1).all() and d.cash_weight.between(-1e-9,1+1e-9).all()
        assert (d.planned_exits<=d.requested_quota+1e-12).all()
        assert d.requested_quota.between(0,manifest['n_drop']+1e-12).all()
        assert manifest['n_drop']==int(np.ceil(manifest['topk']*.1))
        for fw,sub in d.groupby('framework'):
            native=sub[sub.variant=='native'].set_index('date').sort_index()
            for variant,a in sub.groupby('variant'):
                before=a[a.date<pd.Timestamp(c.C['activation_date'])].set_index('date').sort_index()
                for col in ['net_return','turnover','cost','cash_weight']:
                    np.testing.assert_allclose(before[col],native.loc[before.index,col],rtol=0,atol=1e-14)
            if line==2:
                active=sub[sub.date>=pd.Timestamp(c.C['activation_date'])]
                p=active[active.variant=='confirmed'].set_index('date').sort_index()
                same=active[active.variant=='quota_same_day'].set_index('date').sort_index()
                lag=active[active.variant=='quota_lag5'].set_index('date').sort_index()
                np.testing.assert_allclose(p.planned_exits,same.requested_quota,atol=1e-14)
                np.testing.assert_allclose(p.planned_exits.shift(5).fillna(0),lag.requested_quota,atol=1e-14)
                budget_error=max(budget_error,float(abs(p.planned_exits-same.requested_quota).max()))
        if line==3:
            active=d[d.date>=pd.Timestamp(c.C['activation_date'])]
            assert active.groupby(['date','variant']).target_exposure.nunique().max()==1
            assert active.target_exposure.between(.25,1.).all()
        rows+=len(d)
        print(f'{c.NAMES[line]}/{market}: continuous state, cap10 and controls PASS',flush=True)
    (results/'audit.json').write_text(json.dumps({'status':'passed','line':line,'daily_rows_checked':rows,
                                                'max_native_reference_error':maximum,'max_shared_quota_error':budget_error,
                                                'audit_code_sha256':c.sha(__file__)},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',action='store_true')
    parser.add_argument('--line',type=int,choices=[1,2,3])
    args=parser.parse_args()
    if args.inputs:audit_inputs()
    if args.line:audit_line(args.line)
