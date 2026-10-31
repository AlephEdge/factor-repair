import unittest
import numpy as np
from scripts.run_factorwise_pilot import choose

class FactorwisePilotTests(unittest.TestCase):
    def test_each_factor_can_choose_different_repair(self):
        q=np.array([[0.,0.],[.1,-.1],[-.1,.1]])
        self.assertEqual(choose([q,q],[0,0]).tolist(),[1,2])

    def test_sticky_rejects_a_one_quarter_spike(self):
        q1=np.array([[0.],[.01],[.5]])
        q2=np.array([[0.],[.01],[-.1]])
        self.assertEqual(choose([q1,q2],[1]).tolist(),[2])
        self.assertEqual(choose([q1,q2],[1],True).tolist(),[1])

    def test_no_improvement_prefers_original_and_warmup_holds(self):
        q=np.array([[0.],[-.1],[-.2]])
        self.assertEqual(choose([q],[2]).tolist(),[2])
        self.assertEqual(choose([q,q],[2]).tolist(),[0])
