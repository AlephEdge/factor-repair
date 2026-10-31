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
        before=choose_operations(a,'2020Q1').iloc[0]
        after=choose_operations(b,'2020Q1').iloc[0]
        self.assertEqual(before.candidate,after.candidate)
        self.assertEqual(before.predicted_gain,after.predicted_gain)
        self.assertEqual(before.evidence_quarters,after.evidence_quarters)

    def test_older_quarters_and_market_direction_do_not_select_the_condition(self):
        a=history();b=a.copy()
        b.loc[b.quarter<'2019Q3','return']=999
        b['benchmark_return']=-b['benchmark_return']
        before=choose_operations(a,'2020Q1').iloc[0]
        after=choose_operations(b,'2020Q1').iloc[0]
        self.assertEqual(before.candidate,after.candidate)
        self.assertEqual(before.predicted_gain,after.predicted_gain)
        self.assertEqual(before.evidence_quarters,'2019Q3|2019Q4')

    def test_negative_evidence_uses_original(self):
        a=history();a.loc[a.candidate!='original','return']=-.1
        result=choose_operations(a,'2020Q1')
        self.assertTrue(result.candidate.eq('original').all())

    def test_new_universe_has_no_invented_prepublication_history(self):
        a=history();a=a[a.quarter>='2020Q1']
        result=choose_operations(a,'2020Q1')
        self.assertTrue(result.candidate.eq('original').all())

class MainFigureTests(unittest.TestCase):
    def test_quarter_end_curve_compounds_daily_aggregate_returns(self):
        from plots.current_validation.plot_unified import cumulative_quarters
        rows=[]
        for policy,returns in [('original',[.1,.1,.1]),('market_state',[.2,0.,0.]),
                               ('residual_typed_gp',[9.,9.,9.])]:
            for date,r in zip(['2020-01-02','2020-03-31','2020-04-01'],returns):
                rows.append({'market':'sp500','policy':policy,'date':date,'net_return':r})
        result=cumulative_quarters(pd.DataFrame(rows),'sp500')
        self.assertAlmostEqual(result.loc['2020Q1','original'],.21)
        self.assertAlmostEqual(result.loc['2020Q2','original'],.331)
        self.assertAlmostEqual(result.loc['2020Q2','market_state'],.2)
        self.assertEqual(set(result.columns),{'original','market_state'})

    def test_figure_rejects_a_missing_simple_b_account(self):
        from plots.current_validation.plot_unified import cumulative_quarters
        data=pd.DataFrame([{'market':'sp500','policy':'original','date':'2020-01-02','net_return':.1},
                           {'market':'sp500','policy':'residual_typed_gp','date':'2020-01-02','net_return':.2}])
        with self.assertRaisesRegex(ValueError,'unpaired original/B'):
            cumulative_quarters(data,'sp500')

if __name__=='__main__':unittest.main()
