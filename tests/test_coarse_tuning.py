import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from factor_repair.coarse_tuning import (configured, decision_start, execution_schedule,
    condition_prediction, predict_candidate)
from factor_repair.data_provider import ResearchData
from factor_repair.signal_evaluation import ExecutionSettings

ROOT=Path(__file__).resolve().parents[1]
PLAN=json.loads((ROOT/'configs/coarse_tuning.json').read_text())


def test_every_exposed_parameter_has_a_coarse_grid_and_default():
    for definition in PLAN['methods'].values():
        assert set(definition['defaults'])==set(definition['grid'])
        for key,values in definition['grid'].items():
            assert len(set(values))>=3
            assert definition['defaults'][key] in values


def test_two_month_calendar_updates_and_other_scales():
    assert decision_start('2024-06-29',2)==pd.Timestamp('2024-05-01')
    assert decision_start('2024-07-01',2)==pd.Timestamp('2024-07-01')
    assert decision_start('2024-06-29',3)==pd.Timestamp('2024-04-01')
    assert decision_start('2024-12-31',6)==pd.Timestamp('2024-07-01')
    with pytest.raises(ValueError):decision_start('2024-01-01',5)


def test_common_execution_gates_preserve_marks_and_actual_trade_blocks():
    dates=pd.bdate_range('2024-03-25','2024-04-05')
    frame=pd.DataFrame({'date':dates,'asset':'x','can_buy':True,'can_sell':True,
        'eligible':True,'mark_return':np.arange(len(dates))/1000})
    frame.loc[0,'can_buy']=False
    weekly=execution_schedule(frame,'weekly')
    assert weekly.loc[weekly.can_sell,'date'].tolist()==[pd.Timestamp('2024-03-25'),pd.Timestamp('2024-04-01')]
    assert not weekly.loc[0,'can_buy']
    pd.testing.assert_frame_equal(weekly[['date','asset','eligible','mark_return']],frame[['date','asset','eligible','mark_return']])
    monthly=execution_schedule(frame,'monthly')
    assert monthly.loc[monthly.can_sell,'date'].tolist()==[pd.Timestamp('2024-03-25'),pd.Timestamp('2024-04-01')]
    pd.testing.assert_frame_equal(execution_schedule(frame,'daily'),frame)


def test_parameter_context_restores_original_module_even_after_exception():
    from factor_repair.methods import measurement_recovery as module
    before=(module.NOISE_SIGMA,module._network,module.BATCH_SIZE)
    params=dict(PLAN['methods']['measurement_recovery']['defaults'],noise_sigma=.6,width=32)
    with pytest.raises(RuntimeError):
        with configured('measurement_recovery',params):
            assert module.NOISE_SIGMA==.6
            assert module._network is not before[1]
            raise RuntimeError('interrupted candidate')
    assert (module.NOISE_SIGMA,module._network,module.BATCH_SIZE)==before


def test_decision_default_prediction_is_exactly_the_original():
    from factor_repair.methods import decision_focused as module
    obs=pd.DataFrame(dict(date=pd.to_datetime(['2024-01-02']*3),asset=['a','b','c'],
        A=[-.8,.2,.7],liquidity=[-1.,0.,1.],volatility=[.5,.2,-.6],regime=[.01]*3))
    model=dict(theta=np.array([.3,-.4,.1,.2,-.1,.5]),scale=.01)
    before=module.predict(model,obs,factors=['A'],directions={'A':1})
    with configured('decision_focused',PLAN['methods']['decision_focused']['defaults']):
        after=module.predict(model,obs,factors=['A'],directions={'A':1})
    pd.testing.assert_frame_equal(before,after,check_exact=True)


def toy_history():
    dates=pd.bdate_range('2023-01-02','2023-06-30')
    obs=pd.DataFrame([(d,a) for d in dates for a in ['a','b']],columns=['date','asset'])
    obs['eligible']=True;obs['A']=np.tile([-.2,.8],len(dates))
    obs['liquidity']=np.tile([1.,-1.],len(dates));obs['volatility']=-obs.liquidity
    obs['regime']=.01
    execution=obs[['date','asset','eligible']].assign(can_buy=True,can_sell=True,
        mark_return=np.tile([.01,-.005],len(dates)),benchmark_return=0.,stale_mark=False)
    outcomes=obs[['date','asset']].assign(target=0.,label_end=obs.date+pd.Timedelta(days=1),label_valid=True)
    return ResearchData('toy',obs,outcomes,execution,{'A':'a'},{},dict(actual_end='2023-06-30'))


def test_condition_choices_do_not_depend_on_future_returns():
    history=toy_history();settings=ExecutionSettings(topk=1,n_drop=1,buy_cost_bps=0,sell_cost_bps=0)
    obs=history.observations[history.observations.date.between('2023-03-01','2023-04-30')]
    params=dict(PLAN['methods']['condition']['defaults'],lookback_months=2,update_months=1)
    before,records=condition_prediction(obs,history,params,['A'],{'A':1},settings)
    future=history.execution.date>=pd.Timestamp('2023-05-01')
    history.execution.loc[future,'mark_return']=.5
    after,_=condition_prediction(obs,history,params,['A'],{'A':1},settings)
    pd.testing.assert_frame_equal(before,after,check_exact=True)
    for row in records:
        assert pd.Timestamp(row['evidence_label_end_max'])<pd.Timestamp(row['decision'])


def test_sobol_search_size_and_coefficient_range_are_candidate_parameters():
    params=dict(PLAN['methods']['decision_focused']['defaults'],search_power=3,coefficient_range=.5)
    with configured('decision_focused',params) as module:
        values=module.qmc.Sobol(6,scramble=True,seed=7).random_base2(4)*4-2
    assert values.shape==(8,6)
    assert np.max(np.abs(values))<=.5


def test_cache_compatibility_never_ignores_numerical_code_or_search_grid_changes():
    from copy import deepcopy
    from scripts.run_coarse_tuning import numerical_inputs
    inputs=dict(data={'sha256':'data'},config={'grid':[1,2,3]},sources=[
        dict(path='scripts/run_coarse_tuning.py',sha256='runner-v1'),
        dict(path='src/factor_repair/coarse_tuning.py',sha256='numerics-v1')])
    updated=deepcopy(inputs);updated['sources'][0]['sha256']='runner-v2'
    assert numerical_inputs(inputs)==numerical_inputs(updated)
    updated['sources'][1]['sha256']='numerics-v2'
    assert numerical_inputs(inputs)!=numerical_inputs(updated)
    updated=deepcopy(inputs);updated['config']['grid']=[1,2,4]
    assert numerical_inputs(inputs)!=numerical_inputs(updated)
