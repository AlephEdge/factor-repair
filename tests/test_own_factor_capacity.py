import numpy as np
import pandas as pd
import pytest
from factor_repair.methods import own_factor_capacity as m
from tests.test_profit_payoff import data


@pytest.mark.parametrize('family', ['polynomial', 'boosted_tree', 'mlp'])
def test_settlement_bounds_and_own_factor_only(family):
    source = data()
    params = dict(family=family, months=12, target='rank', degree=3,
                  regularization=.01, depth=2, width=8, steps=5, min_leaf=2)
    fitted = m.fit(source, cutoff='2023-01-01', factors=['A'], directions={'A':1}, params=params)
    source.outcomes.loc[0,'target'] = 1e20
    other = m.fit(source, cutoff='2023-01-01', factors=['A'], directions={'A':1}, params=params)
    np.testing.assert_allclose(fitted['curves'], other['curves'])
    assert pd.Timestamp(fitted['record']['max_label_end']) < pd.Timestamp('2023-01-01')
    obs = source.observations.iloc[:31].copy()
    before = m.predict(fitted, obs, factors=['A'], directions={'A':1}, amplitude=.5)
    after = m.predict(fitted, obs.assign(unrelated=1e20,target=-1e20), factors=['A'], directions={'A':1}, amplitude=.5)
    pd.testing.assert_frame_equal(before, after)
    assert np.max(np.abs(before.A-obs.A)) <= .5000001
    assert before.loc[obs.A.eq(0),'A'].eq(0).all()
    identity = m.predict(fitted, obs, factors=['A'], directions={'A':1}, amplitude=0)
    np.testing.assert_allclose(identity.A, obs.A)


def test_aggregation_is_exact_for_weighted_squared_loss():
    source = data()
    statistics, _ = m.training_statistics(source,'2023-01-01',['A'],{'A':1},12,'rank')
    x,y,w,_ = statistics[0]
    assert w.sum() == pytest.approx(1.)
    assert len(x)==31
    assert np.isfinite(y).all()
    raw=source.supervised(pd.Timestamp('2023-01-01'),start=pd.Timestamp('2022-01-01'))
    target=raw.groupby('date').target.rank(pct=True).to_numpy()*2-1
    weights=1/raw.groupby('date').date.transform('size').to_numpy(float)
    weights/=weights.sum();target/=np.sqrt(np.sum(weights*target*target))
    a=raw.A.to_numpy()
    direct=np.sum(weights*((a*a-target)**2-(a-target)**2))
    compressed=np.sum(w*((x*x-y)**2-(x-y)**2))
    assert direct==pytest.approx(compressed,abs=1e-12)


@pytest.mark.parametrize('family',['polynomial','boosted_tree','mlp'])
def test_general_residual_keeps_only_own_input_and_amplitude_bound(family):
    from factor_repair.methods import own_factor_transforms as transform
    source=data();params=dict(family=family,months=12,target='rank',degree=3,
        regularization=.01,depth=2,width=8,steps=5,min_leaf=2)
    model=m.fit(source,cutoff='2023-01-01',factors=['A'],directions={'A':1},params=params)
    observations=source.observations.iloc[:31]
    output=transform.predict(model,observations,factors=['A'],directions={'A':1},amplitude=.5,mode='direct')
    assert np.max(np.abs(output.A-observations.A))<=.5000001
    expected=observations.A+.5*np.interp(observations.A,m.GRID,
        np.tanh(transform.raw_grid(model)[0]-m.GRID))
    np.testing.assert_allclose(output.A,expected,atol=1e-7)


def test_heads_cannot_observe_other_factors():
    source=data();source.observations['B']=np.sin(np.arange(len(source.observations)))
    params=dict(family='mlp',months=12,target='rank',width=8,depth=1,steps=5,regularization=.01)
    model=m.fit(source,cutoff='2023-01-01',factors=['A','B'],directions={'A':1,'B':1},params=params)
    obs=source.observations.iloc[:31].copy()
    expected=m.predict(model,obs,factors=['A','B'],directions={'A':1,'B':1},amplitude=1)
    obs['B']*=100
    changed=m.predict(model,obs,factors=['A','B'],directions={'A':1,'B':1},amplitude=1)
    np.testing.assert_array_equal(expected.A,changed.A)
    solo=m.fit(source,cutoff='2023-01-01',factors=['A'],directions={'A':1},params=params)
    np.testing.assert_allclose(solo['curves'][0],model['curves'][0],atol=2e-5)
