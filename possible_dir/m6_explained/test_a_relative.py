"""Behavioral checks for the new decision rule, independent of realized profits."""
import unittest
import numpy as np
import pandas as pd
import a_relative_replay as s


def synthetic(seed=11):
    rng=np.random.default_rng(seed);dates=pd.bdate_range('2018-01-01',periods=1000)
    original=rng.normal(0,.01,len(dates))
    x=pd.DataFrame({'original':original},index=dates)
    for k in s.DIMS:
        x[k+'_high']=original+rng.normal(.0001,.001,len(dates))
        x[k+'_low']=original+rng.normal(-.0001,.001,len(dates))
    return x


class ARTests(unittest.TestCase):
    def test_t_minus_one_and_future_returns_cannot_change_a_decision(self):
        x=synthetic();boundary=780;changed=x.copy()
        changed.iloc[boundary-1:]=np.random.default_rng(9).normal(0,.2,changed.iloc[boundary-1:].shape)
        a,da=s.policies_from_shadows(x);b,db=s.policies_from_shadows(changed)
        for key in a:np.testing.assert_array_equal(a[key][:boundary+1],b[key][:boundary+1])
        # Daily return diagnostics are inputs; only lagged decision evidence is invariant.
        decision_columns=[k for k in da if not k.startswith(('high_excess_','low_excess_'))]
        pd.testing.assert_frame_equal(da[decision_columns].iloc[:boundary+1],db[decision_columns].iloc[:boundary+1])

    def test_common_return_change_has_no_effect_on_excess_signal(self):
        x=synthetic();shift=pd.Series(np.linspace(-.02,.02,len(x)),index=x.index)
        a,_=s.policies_from_shadows(x);b,_=s.policies_from_shadows(x.add(shift,axis=0))
        for key in a:np.testing.assert_allclose(a[key],b[key],rtol=0,atol=2e-13)

    def test_both_sides_losing_shuts_repair_off_and_retains_native_control(self):
        x=synthetic()
        for k in s.DIMS:
            x[k+'_high']=x.original-.0001;x[k+'_low']=x.original-.0002
        policies,_=s.policies_from_shadows(x)
        assert abs(policies['M6_q'][-1]).sum()>.99
        np.testing.assert_array_equal(policies['M6_A_q'],0.)
        np.testing.assert_array_equal(policies['M6_gateA_q'],0.)

    def test_direction_is_raw_best_excess_and_gate_does_not_redistribute(self):
        x=synthetic()
        for i,k in enumerate(s.DIMS):
            x[k+'_high']=x.original+(.0002 if i<3 else -.0001)
            x[k+'_low']=x.original+(.0001 if i<3 else -.0002)
        policies,_=s.policies_from_shadows(x)
        np.testing.assert_allclose(policies['M6_A_q'][-1,:3],1/3)
        np.testing.assert_array_equal(policies['M6_A_q'][-1,3:],0.)
        np.testing.assert_array_equal(policies['M6_gateA_q'][-1,:3],policies['M6_q'][-1,:3])
        assert abs(policies['M6_gateA_q'][-1]).sum()<.51
        for p in policies.values():assert abs(p).sum(axis=1).max()<=1+1e-12


if __name__=='__main__':unittest.main()
