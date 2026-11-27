import unittest
import numpy as np
import pandas as pd
from factor_repair.expressions import evaluate
import scripts.run_unified_study as study
from scripts.analysis.evaluate_market_specific_operations import CANDIDATES
from scripts.analysis.evaluate_online_policy_portfolio import canonical_expression
from scripts.run_b_new_study import BLEND_CANDIDATES,blend_candidates,blend_expression

def history(names):
    rows=[]
    for q in ['2019Q1','2019Q2','2019Q3','2019Q4','2020Q1','2020Q2']:
        for name in ['original',*names]:
            rows.append({'quarter':q,'candidate':name,'return':.01+(0 if name=='original' else .005*names.index(name))})
    return pd.DataFrame(rows)

class BlendConditionTests(unittest.TestCase):
    def test_c1_c2_are_zero_one_and_a_lone_condition_earns_its_share(self):
        # Rows: C1C2 = 11, 10, 01, 00 for high volatility and high liquidity.
        env={'A':np.ones(4),'volatility':np.array([.6,.6,-.6,-.6]),'liquidity':np.array([.3,-.3,.3,-.3])}
        result=evaluate(blend_expression('A','blend_vol_high_liq_high'),env)
        np.testing.assert_allclose(result,[1.5,1+.5*.36/.45,1+.5*.09/.45,1.])

    def test_every_candidate_matches_the_formula(self):
        v=np.array([.9,-.9,.1,0.,0.,.6,-.2,.4]);l=np.array([.1,.1,-.9,0.,.5,.6,-.8,0.])
        env={'A':np.linspace(-1,1,8),'volatility':v,'liquidity':l}
        total=v*v+l*l;safe=np.where(total>0,total,1)
        for name,(vol,liq) in BLEND_CANDIDATES.items():
            c1=(v>0) if vol=='gt' else (v<0);c2=(l>0) if liq=='gt' else (l<0)
            c0=(c1*v*v+c2*l*l)/safe
            with self.subTest(candidate=name):
                np.testing.assert_allclose(evaluate(blend_expression('A',name),env),env['A']*(1+.5*c0))
                self.assertTrue(((c0>=0)&(c0<=1)).all())

    def test_both_ranks_at_the_median_keep_a(self):
        env={'A':np.array([2.]),'volatility':np.zeros(1),'liquidity':np.zeros(1)}
        for name in BLEND_CANDIDATES:
            np.testing.assert_allclose(evaluate(blend_expression('A',name),env),[2.])

    def test_original_keeps_the_factor(self):
        self.assertEqual(blend_expression('KMID','original'),'KMID')

class BlendSelectionTests(unittest.TestCase):
    def test_two_quarter_rule_chooses_among_blend_candidates_without_future_data(self):
        names=list(BLEND_CANDIDATES);a=history(names);b=a.copy();b.loc[b.quarter>='2020Q1','return']=100
        with blend_candidates():
            before=study.choose_operations(a,'2020Q1').iloc[0]
            after=study.choose_operations(b,'2020Q1').iloc[0]
        self.assertEqual(before.candidate,names[-1])
        self.assertEqual(before.evidence_quarters,'2019Q3|2019Q4')
        self.assertEqual(before.candidate,after.candidate)
        self.assertEqual(before.predicted_gain,after.predicted_gain)

    def test_import_and_exit_leave_the_original_study_untouched(self):
        self.assertEqual(study.CANDIDATES,CANDIDATES)
        self.assertIs(study.canonical_expression,canonical_expression)
        with self.assertRaises(RuntimeError):
            with blend_candidates():
                self.assertEqual(study.CANDIDATES,list(BLEND_CANDIDATES))
                raise RuntimeError
        self.assertEqual(study.CANDIDATES,CANDIDATES)
        self.assertIs(study.canonical_expression,canonical_expression)

if __name__=='__main__':unittest.main()
