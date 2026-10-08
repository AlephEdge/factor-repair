import unittest
import pandas as pd
from scripts.run_unified_study import choose_operations,CANDIDATES

def history():
    rows=[]
    for i,q in enumerate(['2019Q1','2019Q2','2019Q3','2019Q4','2020Q1','2020Q2']):
        for name in ['original',*CANDIDATES]:
            rows.append({'quarter':q,'candidate':name,'return':.01+(0 if name=='original' else .005*CANDIDATES.index(name)),
                'benchmark_return':.02 if i%2 else -.01})
    return pd.DataFrame(rows)

class UnifiedProtocolTests(unittest.TestCase):
    def test_selection_does_not_change_when_current_or_future_outcomes_change(self):
        a=history();b=a.copy();b.loc[b.quarter>='2020Q1','return']=100
        for country in ['cn','us']:
            before=choose_operations(a,country,'2020Q1').iloc[0]
            after=choose_operations(b,country,'2020Q1').iloc[0]
            self.assertEqual(before.candidate,after.candidate)
            self.assertEqual(before.predicted_gain,after.predicted_gain)
            self.assertEqual(before.evidence_quarters,after.evidence_quarters)

    def test_negative_evidence_uses_original(self):
        a=history();a.loc[a.candidate!='original','return']=-.1
        result=choose_operations(a,'cn','2020Q1')
        self.assertTrue(result.candidate.eq('original').all())

    def test_new_universe_has_no_invented_prepublication_history(self):
        a=history();a=a[a.quarter>='2020Q1']
        result=choose_operations(a,'cn','2020Q1')
        self.assertTrue(result.candidate.eq('original').all())

if __name__=='__main__':unittest.main()
