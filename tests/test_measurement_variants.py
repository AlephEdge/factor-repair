"""Verify corruption and repair semantics independently of trading outcomes."""
import numpy as np
import pandas as pd
import pytest
from factor_repair.methods import measurement_variants as method
from factor_repair.methods import measurement_recovery as base


def test_sparse_corruption_is_local_and_two_views_independent():
    torch=pytest.importorskip('torch');z=torch.zeros((10000,4))
    x,y,mask=method.corrupt(torch,z,'sparse',.6,.1,torch.Generator().manual_seed(2))
    assert .08<float((x!=0).float().mean())<.12
    assert abs(float((x*y).mean()))<.003
    assert mask.all()


def test_masked_reconstruction_cannot_read_its_target():
    torch=pytest.importorskip('torch')
    net=torch.nn.Linear(4,2,bias=False)
    with torch.no_grad():net.weight.fill_(.5)
    model=method.RecoveryModel(('A','B'),('A','B'),{'A':1,'B':1},net,{'mode':'masked'},np.ones(2))
    x=np.array([[.1,.2],[.3,.4]],dtype='float32')
    before=method.estimates(model,x);x[:,0]+=10
    after=method.estimates(model,x)
    np.testing.assert_array_equal(before[:,0],after[:,0])
    assert not np.array_equal(before[:,1],after[:,1])


def test_gating_blend_and_passthrough_are_exact():
    factors=('A','OPEN0');directions={'A':1,'OPEN0':-1}
    model=method.RecoveryModel(factors,('A',),directions,None,{},np.array([.1]))
    frame=pd.DataFrame({'date':pd.to_datetime(['2024-01-02']*2),'asset':['a','b'],'A':[.1,.2],'OPEN0':[.4,.5]})
    estimate=np.array([[.15],[.8]])
    output=method.signals(model,frame,.5,2.,estimate=estimate)
    np.testing.assert_allclose(output.A,[.1,.5])
    np.testing.assert_array_equal(output.OPEN0,-frame.OPEN0)
    zero=method.signals(model,frame,0.,0.,estimate=estimate)
    np.testing.assert_array_equal(zero.A,frame.A)
    pd.testing.assert_frame_equal(output[['date','asset']],frame[['date','asset']])
