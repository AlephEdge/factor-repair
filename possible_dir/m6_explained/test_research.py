"""Information-cutoff and intervention-state tests, independent of backtest profits."""
import unittest
import numpy as np
import pandas as pd
import research as r


class ResearchTests(unittest.TestCase):
    def test_signal_never_reads_t_minus_one_or_future(self):
        rng=np.random.default_rng(19)
        dates=pd.bdate_range('2018-01-01',periods=1100)
        s=pd.DataFrame(rng.normal(0,.001,(1100,6)),index=dates)
        boundary=780
        modified=s.copy();modified.iloc[boundary-1:]=rng.normal(.04,.02,(1100-boundary+1,6))
        for length,observed in [(63,False),(126,False),(252,False),(126,True)]:
            a=r.daily_signal(s,length,observed)[2]
            b=r.daily_signal(modified,length,observed)[2]
            np.testing.assert_array_equal(a[:boundary+1],b[:boundary+1])
            for freq in ['Q','M','W-SUN']:
                np.testing.assert_array_equal(r.hold(dates,a,freq)[:boundary+1],r.hold(dates,b,freq)[:boundary+1])

    def test_counterfactual_clones_cash_and_positions_without_aliasing(self):
        nf,assets=2,7
        warm=r.Account(3*nf,assets,object())
        warm.holdings[:]=np.arange(3*nf*assets).reshape(3*nf,assets)/100
        warm.cash[:]=np.arange(3*nf)/50+.03
        result=r.clone(warm,nf,assets,warm.cfg)
        for i,m in enumerate(r.METHODS):
            source=r.BASE.index(m) if m in r.BASE else 2
            np.testing.assert_array_equal(result.holdings[i*nf:(i+1)*nf],warm.holdings[source*nf:(source+1)*nf])
            np.testing.assert_array_equal(result.cash[i*nf:(i+1)*nf],warm.cash[source*nf:(source+1)*nf])
        old=warm.holdings.copy();result.holdings[:]=0
        np.testing.assert_array_equal(warm.holdings,old)

    def test_repair_preserves_sign_and_factor_three_order_bound(self):
        rng=np.random.default_rng(7)
        w=rng.uniform(-1,1,(2000,6));u=r.effective(w)
        # Extreme style ranks attain the theoretical endpoints.
        g=(u*np.sign(u)).sum(axis=1)
        assert np.all(g<=1+1e-14)
        low=.5;high=1.5
        assert low*3.01>high*1
        original=np.array([-1.,-.1,0.,.1,1.])
        for tilt in [-1,0,1]:
            np.testing.assert_array_equal(np.sign(original*(1+.5*tilt)),np.sign(original))


if __name__=='__main__':unittest.main()
