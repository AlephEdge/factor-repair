"""Fixed capacity and exact paid execution, including blocked sales and cash."""
import numpy as np
import pandas as pd
from factor_repair.methods import decision_focused as original
from factor_repair.methods import profit_scaled_decision as method
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals


def fixture():
    dates=pd.bdate_range('2021-12-27',periods=12)
    obs=pd.MultiIndex.from_product([dates,['A','B','C','D']],names=['date','asset']).to_frame(index=False)
    obs['eligible']=True
    obs['F']=np.tile([.9,.4,-.1,-.4],len(dates))
    obs.loc[obs.date>=dates[3],'F']=-obs.loc[obs.date>=dates[3],'F']
    obs['liquidity']=np.tile([1.,.3,-.4,-1.],len(dates)); obs['volatility']=-obs.liquidity
    obs['regime']=.001
    frame=obs[['date','asset','eligible']].copy()
    frame['can_buy']=True; frame['can_sell']=True
    frame.loc[(frame.asset=='A') & (frame.date>=dates[3]),'can_sell']=False
    frame.loc[(frame.asset=='D') & (frame.date==dates[3]),'can_buy']=False
    frame['stale_mark']=~frame.can_sell
    frame['mark_return']=np.tile([.01,-.02,.03,.02],len(dates)); frame['benchmark_return']=.001
    return obs,frame


def test_three_settings_and_original_exact_family():
    obs,_=fixture()
    assert method.AMPLITUDES==(.25,.5,1.)
    library=method.coefficient_candidates()
    assert library.shape==(17,6) and not library[0].any()
    for theta in library:
        assert np.count_nonzero(theta)<=6
        pd.testing.assert_frame_equal(method._score(obs,['F'],{'F':1},theta,.001,.25),
                                      original._score(obs,['F'],{'F':1},theta,.001))
        for amplitude in method.AMPLITUDES:
            score=method._score(obs,['F'],{'F':1},theta,.001,amplitude)
            assert np.max(np.abs(score.F-obs.F))<=amplitude+1e-7


def test_exact_all_fields_with_locked_positions_and_quarter_carry():
    obs,frame=fixture(); settings=ExecutionSettings(topk=1,n_drop=1,investment_fraction=.8)
    table=method._score(obs,['F'],{'F':1},np.zeros(6),.001,.5)
    expected=evaluate_signals(frame,{'x':table},settings,prediction_diagnostics=False).daily
    actual=method.exact_daily(frame,table[['F']].to_numpy(float).T,settings)
    for field in method.FIELDS:
        np.testing.assert_allclose(actual[field],expected[field],atol=2e-14,rtol=2e-13)
    assert actual.blocked_sell.max()>0
    assert actual.cash_weight.max()>0


def test_fit_uses_only_settled_prefix_and_ignores_target_values():
    from dataclasses import asdict
    from factor_repair.data_provider import ResearchData
    obs,frame=fixture()
    outcomes=obs[['date','asset']].copy()
    outcomes['label_end']=outcomes.date+pd.offsets.BDay(1)
    outcomes['target']=0.; outcomes['label_valid']=True
    settings=ExecutionSettings(topk=1,n_drop=1)
    data=ResearchData('test',obs,outcomes,frame,{'F':'F'},{},
        {'execution_settings':asdict(settings)})
    kwargs=dict(cutoff='2022-01-01',factors=['F'],directions={'F':1},params={'amplitude':.5})
    expected=method.fit(data,**kwargs)
    unsettled=outcomes.label_end>=pd.Timestamp('2022-01-01')
    data.execution.loc[unsettled,'mark_return']=100.
    data.observations.loc[unsettled,'F']=100.
    data.outcomes['target']=np.nan
    data.outcomes['label_valid']=False
    actual=method.fit(data,**kwargs)
    assert expected==actual
    assert pd.Timestamp(actual['max_label_end'])<pd.Timestamp('2022-01-01')
    assert actual['original_factor_coefficient']==1
    assert actual['candidates']==17 and actual['coefficient_slots']==6


def test_development_settlement_removes_only_unsettled_tail():
    obs,frame=fixture()
    outcomes=obs[['date','asset']].copy()
    outcomes['label_end']=outcomes.date+pd.offsets.BDay(1)
    outcomes['target']=0.; outcomes['label_valid']=True
    table=method._score(obs,['F'],{'F':1},np.zeros(6),.001,.25)
    settings=ExecutionSettings(topk=1,n_drop=1)
    full=evaluate_signals(frame,{'identity':table},settings,prediction_diagnostics=False).daily
    cutoff=outcomes.label_end.max()
    aligned=evaluate_signals(frame,{'identity':table},settings,outcomes=outcomes,
        settled_through=cutoff-pd.Timedelta(nanoseconds=1),prediction_diagnostics=False).daily
    assert aligned.date.nunique()==full.date.nunique()-1
    pd.testing.assert_frame_equal(aligned.reset_index(drop=True),full.iloc[:-1].reset_index(drop=True))
