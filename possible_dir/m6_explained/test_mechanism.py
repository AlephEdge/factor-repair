"""Checks against future leakage,confounded strength,and incorrect profit attribution."""
import unittest
import numpy as np
import pandas as pd
import mechanism_replay as m


def shadows():
    rng=np.random.default_rng(4);dates=pd.bdate_range('2018-01-01',periods=1200)
    out=pd.DataFrame({'original':rng.normal(0,.01,len(dates))},index=dates)
    for d in m.DIMS:
        for side in ['high','low']:out[d+'_'+side]=out.original+rng.normal(0,.001,len(out))
    return out


class MechanismTests(unittest.TestCase):
    def test_future_returns_never_change_current_quarter_decisions(self):
        x=shadows();boundary=x.index.get_loc('2021-04-01');b=x.copy()
        b.iloc[boundary-1:]=np.random.default_rng(8).normal(0,.1,b.iloc[boundary-1:].shape)
        a,_,_=m.build_policies(x,{});b,_,_=m.build_policies(b,{})
        for key in a:np.testing.assert_allclose(a[key][:boundary+1],b[key][:boundary+1],rtol=0,atol=1e-13,err_msg=key)

    def test_common_strength_controls_really_match(self):
        pol,_,_=m.build_policies(shadows(),{})
        strength=abs(pol['M6_q']).sum(axis=1)
        for key,value in pol.items():
            if key.endswith('_G') or key.startswith(('single_','drop_')) or key in ['M6_winner','M6_equal']:
                active=abs(value).sum(axis=1)>0
                np.testing.assert_allclose(abs(value[active]).sum(axis=1),strength[active],rtol=0,atol=1e-13,err_msg=key)
        assert np.max(abs(pol['M6_q']).sum(axis=1))<=1+1e-12

    def test_B_ramp_is_equal_to_weaker_centered_map_up_to_scale(self):
        rng=np.random.default_rng(12);a=rng.uniform(-1,1,1000);x=rng.uniform(-1,1,1000)
        ramp=a*(1+.5*(1+x)/2)
        weak=1.25*a*(1+.2*x)
        np.testing.assert_allclose(ramp,weak,rtol=0,atol=5e-16)
        np.testing.assert_array_equal(np.argsort(ramp),np.argsort(weak))

    def test_monthly_telescoping_linking_is_exact(self):
        rng=np.random.default_rng(27);a=rng.normal(0,.01,22);b=rng.normal(0,.01,22)
        left=np.r_[1.,np.cumprod(1+a)[:-1]]
        right=np.r_[np.cumprod((1+b)[::-1])[::-1][1:],1.]
        assert abs(((a-b)*left*right).sum()-(np.prod(1+a)-np.prod(1+b)))<1e-14


if __name__=='__main__':unittest.main()
