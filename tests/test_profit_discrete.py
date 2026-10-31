"""Exact-execution, capacity and chronology checks for discrete profit selection."""
import copy
from dataclasses import asdict
import numpy as np
import pandas as pd
from factor_repair.data_provider import ResearchData
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals
from factor_repair.methods import profit_discrete as method


def data(periods=35, stocks=7):
    rng=np.random.default_rng(83)
    dates=pd.bdate_range('2021-01-04',periods=periods)
    n=len(dates)*stocks
    obs=pd.DataFrame(dict(date=np.repeat(dates,stocks),asset=np.tile([f's{i}' for i in range(stocks)],periods),eligible=rng.random(n)>.08,
        liquidity=rng.normal(size=n),volatility=rng.normal(size=n),regime=rng.normal(size=n)*.004,
        A=rng.normal(size=n),B=rng.normal(size=n)))
    outcomes=obs[['date','asset']].copy();outcomes['label_end']=outcomes.date+pd.offsets.BDay(1)
    outcomes['label_valid']=True;outcomes['target']=rng.normal(size=n)*.01
    execution=obs[['date','asset','eligible']].copy()
    execution['can_buy']=rng.random(n)>.1;execution['can_sell']=rng.random(n)>.1
    execution['mark_return']=rng.normal(size=n)*.02
    execution['benchmark_return']=0.;execution['stale_mark']=False
    return ResearchData('nasdaq100',obs,outcomes,execution,{'A':'a','B':'b'}, {},
        {'execution_settings':asdict(ExecutionSettings(topk=2,n_drop=1))})


def test_acceleration_matches_common_exact_execution_with_locked_positions():
    history=data(); factors=['A','B'];directions={'A':1,'B':-1}
    library=method.coefficient_library(.5)
    joined=history.observations.merge(history.execution.drop(columns='eligible'),on=['date','asset'])
    dates,returns,_=method._simulate(joined,factors,np.array([1.,-1.]),library,
        ExecutionSettings(**history.provenance['execution_settings']),sorted(joined.asset.unique()))
    scores=joined[['date','asset']].copy()
    for j,f in enumerate(factors):
        for k,theta in enumerate(library):
            model=dict(coefficients=theta[None,:],factors=[f],directions={f:directions[f]},cutoff='2021-01-01')
            scores[f'{f}_{k}']=method.predict(model,history.observations,factors=[f],directions=directions)[f]
    result=evaluate_signals(history.execution,{'all':scores},ExecutionSettings(**history.provenance['execution_settings']),
        prediction_diagnostics=False,include_signal_accounts=True)
    actual=result.signal_daily.pivot(index='date',columns='signal',values='net_return').reindex(columns=list(scores)[2:])
    np.testing.assert_allclose(actual.to_numpy(),returns.reshape(len(dates),-1),atol=3e-15,rtol=3e-12)


def test_fit_only_reads_strictly_settled_dates_and_invalidates_changed_prefix():
    history=data();cutoff=pd.Timestamp('2021-02-01');factors=['A','B'];directions={'A':1,'B':-1}
    params=dict(identity=False,support_days=15,amplitude=.5)
    history.outcomes.loc[history.outcomes.date==pd.Timestamp('2021-01-29'),'label_end']=cutoff
    before=method.fit(history,cutoff=cutoff,factors=factors,directions=directions,params=params)
    poisoned=copy.deepcopy(history)
    future=poisoned.outcomes.label_end>=cutoff
    poisoned.outcomes.loc[future,['label_valid','target']]=[False,np.nan]
    future_dates=poisoned.outcomes.loc[future,'date'].unique()
    poisoned.execution.loc[poisoned.execution.date.isin(future_dates),'mark_return']=np.nan
    poisoned.observations.loc[poisoned.observations.date.isin(future_dates),['A','B']]=np.nan
    after=method.fit(poisoned,cutoff=cutoff,factors=factors,directions=directions,params=params)
    np.testing.assert_array_equal(before['coefficients'],after['coefficients'])
    assert pd.Timestamp(before['record']['label_end_max'])<cutoff
    assert pd.Timestamp(before['record']['observation_end'])<cutoff
    assert np.count_nonzero(before['coefficients'],axis=1).max()<=2
    assert before['coefficients'].shape==(2,9)
    old_cache=list(method._CACHE.values())[-1]['returns'].copy()
    poisoned.execution.loc[poisoned.execution.date<cutoff,'mark_return']*= -1
    method.fit(poisoned,cutoff=cutoff,factors=factors,directions=directions,params=params)
    new_cache=list(method._CACHE.values())[-1]['returns']
    assert not np.array_equal(old_cache,new_cache)


def test_prediction_has_no_other_factor_or_future_history_dependence():
    history=data();cutoff='2021-02-01';directions={'A':1,'B':-1}
    model=method.fit(history,cutoff=cutoff,factors=['A','B'],directions=directions,
        params=dict(identity=True,support_days=15,amplitude=.5))
    obs=history.observations.loc[history.observations.date>=cutoff].copy().sample(frac=1,random_state=3)
    before=method.predict(model,obs,factors=['A','B'],directions=directions)
    obs['B']*= -9
    after=method.predict(model,obs,factors=['A','B'],directions=directions,history=object())
    np.testing.assert_array_equal(before.A,after.A)
    pd.testing.assert_frame_equal(before[['date','asset']],obs[['date','asset']].reset_index(drop=True))


def test_no_cash_library_and_every_fitted_model_has_unit_original_coefficient():
    history=data();directions={'A':1,'B':-1}
    for params in method.CONFIGURATIONS:
        library=method.coefficient_library(params['amplitude'])
        assert library.shape==(17,9)
        np.testing.assert_array_equal(library[:,0],np.ones(17))
        assert np.count_nonzero(library,axis=1).min()==1
        assert np.count_nonzero(library,axis=1).max()==2
        model=method.fit(history,cutoff='2021-02-01',factors=['A','B'],directions=directions,params=params)
        np.testing.assert_array_equal(model['coefficients'][:,0],np.ones(2))
        assert not np.any(np.all(model['coefficients']==0,axis=1))
    model['coefficients'][0,0]=0.
    observations=history.observations.loc[history.observations.date>='2021-02-01']
    import pytest
    with pytest.raises(ValueError,match='original x coefficient'):
        method.predict(model,observations,factors=['A','B'],directions=directions)


def test_prefix_cache_reuses_deepcopies_extends_and_invalidates_changed_returns(monkeypatch):
    history=data(periods=35);factors=['A','B'];signs=np.array([1.,-1.])
    settings=ExecutionSettings(**history.provenance['execution_settings'])
    params=dict(identity=False,support_days=15,amplitude=.5)
    method._CACHE.clear()
    simulation=method._simulate
    calls=[]
    def counted(days,*args,**kwargs):
        calls.append(pd.DatetimeIndex(sorted(days.date.unique())))
        return simulation(days,*args,**kwargs)
    monkeypatch.setattr(method,'_simulate',counted)
    first_cutoff=pd.Timestamp('2021-02-01')
    later_cutoff=pd.Timestamp('2021-02-12')
    def prior(cutoff):
        copied=copy.deepcopy(history)
        for name in ['observations','outcomes','execution']:
            frame=getattr(copied,name)
            setattr(copied,name,frame.loc[frame.date<cutoff].copy())
        return copied
    first=prior(first_cutoff)
    d1,r1,_,_=method._library_returns(first,first_cutoff,factors,signs,params,settings)
    assert len(calls)==1
    repeated=copy.deepcopy(first)
    d2,r2,_,_=method._library_returns(repeated,first_cutoff,factors,signs,params,settings)
    assert len(calls)==1
    np.testing.assert_array_equal(d1,d2);np.testing.assert_array_equal(r1,r2)
    appended=prior(later_cutoff)
    dates,values,library,_=method._library_returns(appended,later_cutoff,factors,signs,params,settings)
    assert len(calls)==2 and calls[-1].min()>d1.max()
    assert len(calls[-1])==len(dates)-len(d1)
    settled,_=method._settled(appended,later_cutoff)
    joined=appended.observations.loc[appended.observations.date.isin(settled)].merge(
        appended.execution.loc[appended.execution.date.isin(settled)].drop(columns='eligible'),on=['date','asset'])
    fresh_dates,fresh_values,fresh_state=simulation(joined,factors,signs,library,settings,sorted(joined.asset.unique()))
    np.testing.assert_array_equal(dates,fresh_dates)
    np.testing.assert_array_equal(values,fresh_values)
    cache=next(iter(method._CACHE.values()))
    np.testing.assert_array_equal(cache['state'][0],fresh_state[0])
    np.testing.assert_array_equal(cache['state'][1],fresh_state[1])
    changed=copy.deepcopy(appended)
    changed.execution.loc[changed.execution.date==d1[2],'mark_return']*= -2
    changed_dates,changed_values,_,_=method._library_returns(changed,later_cutoff,factors,signs,params,settings)
    assert len(calls)==3 and calls[-1].equals(changed_dates)
    changed_joined=changed.observations.loc[changed.observations.date.isin(settled)].merge(
        changed.execution.loc[changed.execution.date.isin(settled)].drop(columns='eligible'),on=['date','asset'])
    expected_dates,expected_values,_=simulation(changed_joined,factors,signs,library,settings,sorted(joined.asset.unique()))
    np.testing.assert_array_equal(changed_dates,expected_dates)
    np.testing.assert_array_equal(changed_values,expected_values)
    assert not np.array_equal(changed_values,values)
