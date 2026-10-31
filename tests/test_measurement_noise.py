from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scripts.diagnose_measurement_noise import linear_maps, dependencies


def test_independent_linear_controls_reduce_to_scalar_shrinkage():
    reference=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    mean,diagonal,joint=linear_maps(reference,1.)
    np.testing.assert_allclose(mean,0.)
    np.testing.assert_allclose(diagonal,.5)
    np.testing.assert_allclose(joint,np.eye(2)*.5)
    np.testing.assert_allclose(linear_maps(reference,0.)[2],np.eye(2))


def test_joint_linear_control_can_use_correlated_channels():
    rng=np.random.default_rng(3)
    train=np.repeat(rng.normal(size=(20000,1)),2,axis=1)
    mean,diagonal,joint=linear_maps(train,.3)
    truth=np.repeat(rng.normal(size=(20000,1)),2,axis=1)
    observed=truth+rng.normal(0,.3,truth.shape)
    independent=mean+(observed-mean)*diagonal
    combined=mean+(observed-mean)@joint
    assert np.mean((combined-truth)**2)<np.mean((independent-truth)**2)*.7


def test_other_channel_probe_distinguishes_identity_and_joint_mapping():
    torch=pytest.importorskip('torch')
    frame=pd.DataFrame({'date':np.repeat(pd.to_datetime(['2024-01-02','2024-01-03']),8),
        'A':np.tile(np.linspace(-1,1,8),2),'B':np.tile(np.linspace(-1,1,8),2)})
    identity=torch.nn.Linear(2,2,bias=False)
    with torch.no_grad():identity.weight.copy_(torch.eye(2))
    model=SimpleNamespace(modeled_factors=['A','B'],network=identity)
    result=dependencies(model,frame,{'A':1,'B':1})
    assert np.all(result.output_change_rms==0.)
    np.testing.assert_allclose(result.other_channel_mse_increase,0.)
    with torch.no_grad():identity.weight.fill_(.5)
    joint=dependencies(model,frame,{'A':1,'B':1})
    assert joint.loc[joint.test_sigma.eq(0),'other_channel_mse_increase'].gt(0).all()
