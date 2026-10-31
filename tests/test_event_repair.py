import unittest
import numpy as np
import pandas as pd
from gp_repair.event_repair import CANDIDATES, POLICIES, choose, flags, schedules


class EventRepairTests(unittest.TestCase):
    def history(self, count=230):
        index=pd.bdate_range('2020-01-01',periods=count)
        h=pd.DataFrame({p:np.full(count,.0001) for p in ['original',*CANDIDATES]},index=index)
        h[CANDIDATES[0]]=.0005
        f=pd.DataFrame({'benchmark_return':np.zeros(count),'breadth':np.full(count,.5),
                        'mean_ic':np.full(count,.02),'style':np.zeros(count)},index=index)
        return h,f

    def test_selector_has_warmup_and_retains_original_when_no_improvement(self):
        h,_=self.history()
        self.assertEqual(choose(h.iloc[:125])[0],'original')
        self.assertEqual(choose(h)[0],CANDIDATES[0])
        for p in CANDIDATES:h[p]=h.original-.0001
        self.assertEqual(choose(h)[0],'original')

    def test_future_outcomes_cannot_change_past_decisions(self):
        h,f=self.history()
        dates=h.index
        a,e=schedules(dates,h,f)
        cutoff=dates[175]
        altered=h.copy();altered.loc[altered.index>=cutoff,CANDIDATES[1]]=5.
        f2=f.copy();f2.loc[f2.index>=cutoff,'benchmark_return']=-.4
        b,e2=schedules(dates,altered,f2)
        pd.testing.assert_frame_equal(a[a.date<=cutoff],b[b.date<=cutoff])
        pd.testing.assert_frame_equal(e[e.date<=cutoff],e2[e2.date<=cutoff])
        self.assertTrue((pd.to_datetime(e.max_label_end)<pd.to_datetime(e.date)).all())

    def test_event_checks_have_twenty_session_cooldown(self):
        h,f=self.history(400)
        h[CANDIDATES[0]]=.001
        h[CANDIDATES[1]]=.0009
        f.benchmark_return=-.01
        a,e=schedules(h.index,h,f)
        x=e[e.policy=='market_drawdown']
        self.assertGreater(len(x),3)
        indices=h.index.get_indexer(x.date)
        if len(indices)>1:self.assertTrue((np.diff(indices)>=20).all())
        for d in pd.to_datetime(x.date):
            i=h.index.get_loc(d)
            self.assertTrue(i==0 or d.to_period('W')!=h.index[i-1].to_period('W'))

    def test_positive_trend_is_not_itself_a_risk_warning(self):
        h,f=self.history()
        f.benchmark_return=.001
        result=flags(h,f,CANDIDATES[0])
        self.assertFalse(result['volatility_jump'])
        self.assertFalse(result['market_drawdown'])
        self.assertFalse(result['trend_turn'])
        self.assertFalse(result['confirmed_warning'])

    def test_schedule_never_introduces_new_formula_or_second_layer(self):
        h,f=self.history()
        a,e=schedules(h.index,h,f)
        self.assertEqual(set(a.policy),set(POLICIES))
        self.assertTrue(set(a.candidate)<={'original',*CANDIDATES})
