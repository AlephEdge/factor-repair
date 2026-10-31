"""The profit variants remain nine-term causal regressors."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from tests.test_refined_learned import _data
from factor_repair.methods import profit_learned as method


def test_component_masks_never_add_terms():
    for p in method.candidates():
        if p.get('identity'):continue
        mask=method._mask(p)
        assert mask.shape==(9,)
        assert np.isin(mask,[0,1]).all() and 1<=mask.sum()<=9


def test_masked_model_cannot_learn_deleted_coordinates():
    data=_data(periods=400);cutoff=pd.Timestamp('2023-03-01')
    p=dict(mask='linear',support_days=63,half_life=21,update_months=1,prior_strength=1.)
    model=method.fit(data,cutoff=cutoff,factors=['A','B'],directions={'A':1,'B':-1},params=p)
    frame=data.observations[data.observations.date.between(cutoff,'2023-03-10')].reset_index(drop=True)
    before=method.predict(model,frame,factors=['A','B'],directions={'A':1,'B':-1},history=data)
    for record in model['adaptation_records']:
        theta=np.asarray(record['coefficients']);np.testing.assert_array_equal(theta[:,1:],0.)
    changed=deepcopy(data);future=changed.outcomes.label_end>=cutoff
    changed.outcomes.loc[future,'target']=np.nan
    changed.observations.loc[changed.observations.date>=cutoff,['A','B']]=np.nan
    after=method.predict(model,frame,factors=['A','B'],directions={'A':1,'B':-1},history=changed)
    pd.testing.assert_frame_equal(before,after)
    pd.testing.assert_frame_equal(before[['date','asset']],frame[['date','asset']])


def test_fit_cache_tracks_settled_content_without_reading_future_targets(monkeypatch):
    data=_data(periods=400);cutoff=pd.Timestamp('2023-03-01')
    params=dict(mask='linear',support_days=63,half_life=21,update_months=1)
    monkeypatch.setattr(method,'_CACHE',{})
    # The cache boundary is independent of the expensive outer optimizer.
    monkeypatch.setattr(method.base,'_train',lambda tasks,seed:(*method.base._initial(),[]))
    original=method.base._daily_statistics;computed=[]
    def statistics(*args,**kwargs):
        result=original(*args,**kwargs);computed.append(result)
        return result
    monkeypatch.setattr(method.base,'_daily_statistics',statistics)
    def fit(history):
        return method.fit(history,cutoff=cutoff,factors=['A','B'],
            directions={'A':1,'B':-1},params=params)
    fit(data)
    fit(deepcopy(data))
    assert len(computed)==1  # Equivalent contents can safely share statistics.
    settled=data.outcomes.label_end<cutoff
    data.outcomes.loc[settled,'target']*=-1
    fit(data)
    assert len(computed)==2
    np.testing.assert_allclose(computed[1].cross,-computed[0].cross,atol=1e-14)
    past=data.observations.date<cutoff
    data.observations.loc[past,'A']*=-1
    fit(data)
    assert len(computed)==3
    assert not np.allclose(computed[2].cross,computed[1].cross)
    future=data.outcomes.label_end>=cutoff
    data.outcomes.loc[future,'target']=np.nan
    data.outcomes.loc[future,'label_valid']=False
    data.observations.loc[~past,['A','B']]=np.nan
    fit(data)
    assert len(computed)==3


def test_prediction_cannot_change_fitted_factor_orientation():
    data=_data(periods=400);cutoff=pd.Timestamp('2023-03-01')
    params=dict(mask='linear',support_days=63,half_life=21,update_months=1,prior_strength=1.)
    model=method.fit(data,cutoff=cutoff,factors=['A','B'],directions={'A':1,'B':-1},params=params)
    frame=data.observations[data.observations.date.between(cutoff,'2023-03-10')]
    with pytest.raises(ValueError,match='directions cannot change'):
        method.predict(model,frame,factors=['A','B'],directions={'A':-1,'B':-1},history=data)
