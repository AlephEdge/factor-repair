import unittest
from scripts.diagnose_repair_capacity import per_factor_choices,assert_states

class RepairCapacityTests(unittest.TestCase):
    def test_each_factor_selects_own_candidate_not_largest_account(self):
        states=[{'cash':v,'positions':{}} for v in [11.,101.,12.,99.,10.,105.]]
        # Three candidates, two factors with different starting NAV scales.
        self.assertEqual(per_factor_choices(states,2).tolist(),[1,2])

    def test_equal_terminal_nav_prefers_original(self):
        states=[{'cash':1.,'positions':{}} for _ in range(6)]
        self.assertEqual(per_factor_choices(states,2).tolist(),[0,0])

    def test_state_audit_checks_cash_and_positions(self):
        assert_states([{'cash':.2,'positions':{'A':.8}}],[{'cash':.2,'positions':{'A':.8}}])
        with self.assertRaises(AssertionError):
            assert_states([{'cash':.2,'positions':{'A':.8}}],[{'cash':.2,'positions':{'A':.7}}])
