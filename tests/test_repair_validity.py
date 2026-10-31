import unittest
import numpy as np
import pandas as pd
from gp_repair.repair_validity import POLICIES,decision,schedules
from gp_repair.event_repair import CANDIDATES


class RepairValidityTests(unittest.TestCase):
    def history(self,n=350):
        index=pd.bdate_range('2020-01-01',periods=n)
        h=pd.DataFrame({p:np.full(n,.0001) for p in ['original',*CANDIDATES]},index=index)
        h[CANDIDATES[0]]=.0005
        return h

    def test_short_winner_is_not_accepted_if_medium_window_loses(self):
        h=self.history(126);old=CANDIDATES[0];new=CANDIDATES[1]
        h[new]=.0006;h.loc[h.index[-20:],new]=-.001
        for rule in ['relative_20_63','relative_20_63_se']:
            self.assertEqual(decision(rule,h,old,old)[0],old)

    def test_broken_repair_can_fall_back_without_replacing_original(self):
        h=self.history(126)
        for p in CANDIDATES:h[p]=-.001
        old=CANDIDATES[0]
        self.assertEqual(decision('break_then_replace',h,old,old)[0],'original')
        self.assertEqual(decision('revert_restore',h,old,old)[0],'original')

    def test_existing_repair_is_not_replaced_just_because_another_is_better(self):
        h=self.history(126);old=CANDIDATES[0];h[CANDIDATES[1]]=.001
        self.assertEqual(decision('break_then_replace',h,old,old)[0],old)
        self.assertEqual(decision('relative_20_63_se',h,old,old)[0],CANDIDATES[1])

    def test_restore_can_only_restore_original_anchor(self):
        h=self.history(126);anchor=CANDIDATES[0];h[CANDIDATES[1]]=.003
        self.assertEqual(decision('revert_restore',h,'original',anchor)[0],anchor)

    def test_future_changes_do_not_change_previous_schedules(self):
        h=self.history();f=pd.DataFrame(index=h.index)
        a,e=schedules(h.index,h,f,initial=CANDIDATES[0])
        h2=h.copy();cutoff=h.index[200];h2.loc[cutoff:,CANDIDATES[2]]=1.
        b,_=schedules(h.index,h2,f,initial=CANDIDATES[0])
        pd.testing.assert_frame_equal(a[a.date<=cutoff],b[b.date<=cutoff])
        self.assertTrue((pd.to_datetime(e.max_label_end)<pd.to_datetime(e.date)).all())
        dates=h.index
        for p,g in e[(e.policy!='quarterly_63')&e.changed].groupby('policy'):
            self.assertTrue((np.diff(dates.get_indexer(g.date))>=20).all())
        self.assertEqual(set(a.policy),set(POLICIES))
