from dataclasses import asdict
import numpy as np
import pandas as pd
import pytest
from factor_repair.methods import rolling_payoff as method
from tests.test_profit_payoff_dynamic import data


def test_one_window_selection_and_strict_settlement():
    history=data();history.provenance['execution_settings']=dict(history.provenance['execution_settings'])
    model,evaluation=method.fit(history,cutoff='2022-01-01',factors=['A'],directions={'A':1},months=3)
    assert model.selection['internal_validation'] is False
    assert pd.Timestamp(model.selection['history_start'])>=pd.Timestamp('2021-10-01')
    assert pd.Timestamp(model.selection['max_selection_label_end'])<pd.Timestamp('2022-01-01')
    audit=model.selection['audit']
    assert audit['selected_log_wealth']>=audit['original_log_wealth']-1e-12
    assert all(r['selected_log_wealth']>=r['original_log_wealth']-1e-12 for r in model.selection['choices'])
    # An unobserved label and return at the boundary cannot change the model.
    last=history.outcomes.date.eq(history.outcomes.date.max())
    history.outcomes.loc[last,'target']=1e20
    history.execution.loc[last.to_numpy(),'mark_return']=1e20
    other,_=method.fit(history,cutoff='2022-01-01',factors=['A'],directions={'A':1},months=3)
    assert other.corrections==model.corrections
    observation=history.observations.iloc[-17:].assign(date=pd.Timestamp('2022-01-03'))
    before=method.predict(model,observation,factors=['A'],directions={'A':1})
    after=method.predict(model,observation.assign(unrelated=1e20,target=1e20),factors=['A'],directions={'A':1})
    pd.testing.assert_frame_equal(before,after)


def test_identity_when_all_repairs_lose_and_portfolio_safeguard():
    rows=[]
    for date in pd.date_range('2023-01-01',periods=4):
        for factor in ['A','B']:
            for name,value in [('original',.001),('rank__a0.5',-.002)]:
                rows.append(dict(date=date,signal=factor,method=name,net_return=value))
    choices,records,audit=method.choose(pd.DataFrame(rows),['A','B'])
    assert choices=={'A':'original','B':'original'}
    assert audit['selected_log_wealth']==audit['original_log_wealth']


def test_individual_and_aggregate_histories_do_not_get_worse():
    rng=np.random.default_rng(11);rows=[]
    for date in pd.date_range('2023-01-01',periods=20):
        for factor in ['A','B','C']:
            for name in ['original','rank__a0.5','return__a1']:
                rows.append(dict(date=date,signal=factor,method=name,net_return=rng.normal(.001,.01)))
    choices,records,audit=method.choose(pd.DataFrame(rows),['A','B','C'])
    assert audit['selected_log_wealth']>=audit['original_log_wealth']-1e-12
    assert all(r['selected_log_wealth']>=r['original_log_wealth']-1e-12 for r in records)
