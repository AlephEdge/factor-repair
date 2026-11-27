import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import study_common as c
from research_engine import Account,Ranking,Streaks,COLUMNS
from prepare import rank_ic,gate,risk_budget
from factor_repair.execution import average_long_only_portfolios,execution_arrays


def config(topk=4,drop=1):
    return SimpleNamespace(topk=topk,n_drop=drop,buy_cost_bps=5.,sell_cost_bps=15.,investment_fraction=1.)


def fixture():
    rng=np.random.default_rng(8)
    dates=pd.bdate_range('2021-01-01',periods=45)
    n=12
    frame=pd.DataFrame({'date':np.repeat(dates,n),'asset':np.tile([f'a{i:02}' for i in range(n)],len(dates)),
                        'eligible':True,'can_buy':True,'can_sell':True,'mark_return':rng.normal(0,.01,len(dates)*n),
                        'stale_mark':False,'benchmark_return':0.})
    frame.loc[(frame.date>=dates[15])&(frame.asset=='a03'),'eligible']=False
    frame.loc[(frame.date>=dates[12])&(frame.date<=dates[20])&(frame.asset=='a02'),'can_sell']=False
    frame.loc[(frame.date>=dates[5])&(frame.date<=dates[8])&(frame.asset=='a10'),'can_buy']=False
    values=rng.integers(-3,4,size=(3,len(frame))).astype(float)
    values[1,25*n:26*n]=0.
    return frame,values,config()


def run(frame,values,cfg,mode='native',confirmation=3):
    data=execution_arrays(frame)
    account=Account(len(values),len(data['assets']),cfg)
    streak=Streaks(len(values),len(data['assets']))
    rows=[]
    for t,date in enumerate(data['dates']):
        ix=np.flatnonzero(data['ti']==t)
        full=np.zeros((len(values),len(data['assets'])))
        full[:,data['ai'][ix]]=values[:,ix]
        eligible=np.flatnonzero(data['eligible'][t])
        ranking=Ranking(full[:,eligible],eligible,len(data['assets']),cfg.topk)
        streak.update(ranking)
        fields={k:data[k][t] for k in ['can_buy','can_sell','mark_return','stale_mark','benchmark_return']}
        output,_=account.step(ranking,fields,mode=mode,streaks=streak,confirmation=confirmation)
        rows.append(output.mean(axis=0))
    return pd.DataFrame(rows,index=data['dates'],columns=COLUMNS),account


def test_native_matches_production_with_ties_membership_and_blocked_trades():
    frame,values,cfg=fixture()
    expected=average_long_only_portfolios(frame,values,cfg)
    result,_=run(frame,values,cfg)
    for col in expected.columns:
        np.testing.assert_allclose(result[col],expected[col],rtol=0,atol=2e-14)


def test_one_session_confirmation_reduces_to_native():
    frame,values,cfg=fixture()
    a,_=run(frame,values,cfg)
    b,_=run(frame,values,cfg,mode='confirmed',confirmation=1)
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-14)


def fields(n,ret=0.):
    return {'can_buy':np.ones(n,bool),'can_sell':np.ones(n,bool),'mark_return':np.full(n,ret),
            'stale_mark':np.zeros(n,bool),'benchmark_return':0.}


def test_three_session_confirmation_waits_for_persistent_entry_and_exit():
    cfg=config(2,1)
    a=Account(1,4,cfg)
    s=Streaks(1,4)
    initial=Ranking(np.array([[4.,3.,2.,1.]]),np.arange(4),4,2)
    s.update(initial)
    a.step(initial,fields(4),mode='confirmed',streaks=s)
    assert set(np.flatnonzero(a.holdings[0]>1e-12))=={0,1}
    new=Ranking(np.array([[4.,1.,3.,2.]]),np.arange(4),4,2)
    for day in range(3):
        s.update(new)
        _,q=a.step(new,fields(4),mode='confirmed',streaks=s)
        assert q[0]==(1 if day==2 else 0)
    assert set(np.flatnonzero(a.holdings[0]>1e-12))=={0,2}


def test_zero_quota_still_allows_forced_membership_removal():
    a=Account(1,4,config(2,1))
    r=Ranking(np.array([[4.,3.,2.,1.]]),np.arange(4),4,2)
    a.step(r,fields(4))
    r=Ranking(np.array([[1.,3.,2.]]),np.array([1,2,3]),4,2)
    output,q=a.step(r,fields(4),quota=np.array([0]))
    assert q[0]==0 and a.holdings[0,0]==0
    assert output[0,COLUMNS.index('forced_exit_requests')]==1


def test_cash_budget_changes_real_exposure_and_charges_fees():
    a=Account(1,4,config(2,1))
    r=Ranking(np.array([[4.,3.,2.,1.]]),np.arange(4),4,2)
    output,_=a.step(r,fields(4,.1),rho=.5)
    np.testing.assert_allclose(output[0,COLUMNS.index('cost')],.5*.0005,atol=1e-15)
    np.testing.assert_allclose(output[0,COLUMNS.index('net_return')],.5*.1-.5*.0005,atol=1e-15)
    assert a.cash[0]>.49


def test_risk_reduction_respects_locked_holdings_and_cash_budget():
    a=Account(1,4,config(2,1))
    r=Ranking(np.array([[4.,3.,2.,1.]]),np.arange(4),4,2)
    a.step(r,fields(4))
    before=a.holdings[0,0]
    f=fields(4)
    f['can_sell'][0]=False
    output,_=a.step(r,f,rho=.25)
    assert a.holdings[0,0]==before and a.cash[0]>=-1e-12
    assert output[0,COLUMNS.index('blocked_sell')]>0
    assert output[0,COLUMNS.index('cash_weight')]<.75


def test_cloning_preserves_state_and_does_not_mutate_reference():
    a=Account(1,4,config(2,1))
    a.holdings[0,0]=.4;a.cash[0]=.6
    b=a.clone()
    assert b.state_error(a)==0
    b.holdings[0,0]=0
    assert a.holdings[0,0]==.4


def test_rank_ic_is_scale_invariant_and_handles_ties():
    score=np.array([[1.,2.,2.,4.,5.],[5.,4.,3.,2.,1.],[1.,1.,1.,1.,1.]])
    returns=np.arange(5.)
    result=rank_ic(score,returns)
    assert result[0]>.9 and result[1]<-.99 and result[2]==0
    np.testing.assert_allclose(result,rank_ic(score*10+7,returns))


def test_gate_requires_healthy_base_and_confirmed_negative_increment():
    assert gate(np.full(63,.1),np.full(63,-.02))['strength']==.5
    assert gate(np.full(63,-.1),np.full(63,-.02))['strength']==1.
    assert gate(np.full(63,.1),np.zeros(63))['strength']==1.
    assert gate(np.full(62,.1),np.full(62,-.02))['eligible'] is False


def test_risk_budget_is_causal_and_shared_from_A():
    dates=pd.bdate_range('2020-01-01',periods=900)
    rng=np.random.default_rng(5)
    native=pd.DataFrame({'date':dates,'framework':'A','net_return':rng.normal(0,.01,len(dates))})
    ends=pd.Series(dates+pd.offsets.BDay(1),index=dates)
    a,fixed_a=risk_budget(native,dates,ends)
    native.loc[800:,'net_return']=1.
    b,fixed_b=risk_budget(native,dates,ends)
    np.testing.assert_array_equal(a.rho.iloc[:802],b.rho.iloc[:802])
    assert fixed_a==fixed_b
    assert a.rho.between(.25,1.).all()
    available=a.known_label_end.notna()
    assert (a.loc[available,'known_label_end']<a.loc[available,'budget_decision_date']).all()


def test_block_inference_does_not_count_correlated_markets_as_independent():
    report=c.module('v23_test_report',HERE/'report.py')
    one=pd.DataFrame({'market':'a','quarter':pd.period_range('2022Q3',periods=15,freq='Q').astype(str),
                      'delta':np.sin(np.arange(15.))})
    many=pd.concat([one.assign(market=str(i)) for i in range(6)],ignore_index=True)
    a,b=report.paired_stats(one,'delta'),report.paired_stats(many,'delta')
    for name in ['mean_pp','ci95_low_pp','ci95_high_pp','ci_family_low_pp','ci_family_high_pp','loo_min_pp']:
        np.testing.assert_allclose(a[name],b[name],atol=1e-14)


def test_portfolio_metrics_use_compounded_wealth_and_real_cash():
    report=c.module('v23_test_metrics',HERE/'report.py')
    r=np.r_[np.full(30,.01),np.full(30,-.01)]
    d=pd.DataFrame({name:np.zeros(60) for name in COLUMNS})
    d.net_return=r;d.cash_weight=.5;d.target_exposure=.5
    result=report.metrics(d)
    expected=100*((1.01**30*.99**30)**(252/60)-1)
    np.testing.assert_allclose(result['cagr_pct'],expected)
    np.testing.assert_allclose(result['mean_actual_exposure_pct'],50.)
    np.testing.assert_allclose(result['max_drawdown_pct'],100*(1-.99**30))
